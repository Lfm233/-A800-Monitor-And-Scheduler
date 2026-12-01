"""通过已登录的 AIStation -> Jupyter Server `/api/terminals` WebSocket 在容器内执行命令并采样 nvidia-smi。

关键实现：
- 所有发往容器终端的命令先编码为 UTF-8 Base64（`printf '%s' '<b64>' | base64 -d | bash`），
  彻底避免终端输入回显（PTY echo）将命令参数误解析为 CSV 数据，也避免多行 Python 脚本被交互式 shell 截断。
- 同一标签页内通过 Promise 队列串行化命令执行，防止显存采样与共享盘测峰扫描输出交错。
"""
from __future__ import annotations

import time

from .. import smi
from ..config import SamplerCfg
from ..models import ContainerSample, RequestInfo
from .base import Sampler


_JS_EXEC_IN_JUPYTER = r"""
async ({cmd, timeoutMs}) => {
  const runOnce = async () => {
    const cfgEl = document.getElementById('jupyter-config-data');
    let baseUrl = (document.body && document.body.dataset && document.body.dataset.baseUrl) || '';
    let token = '';
    if (cfgEl) {
      try {
        const cfg = JSON.parse(cfgEl.textContent || '{}');
        if (cfg.baseUrl) baseUrl = cfg.baseUrl;
        if (cfg.token) token = cfg.token;
      } catch (e) {}
    }
    if (!baseUrl) {
      const m = location.pathname.match(/^(.*?\/jupyter\/[^/]+\/)/);
      baseUrl = m ? m[1] : location.pathname.replace(/\/(lab|tree|terminals).*$/, '/');
    }
    if (!baseUrl.endsWith('/')) baseUrl += '/';
    if (!token) {
      const uToken = new URLSearchParams(location.search).get('token');
      if (uToken) token = uToken;
    }

    const xsrfMatch = document.cookie.match(/(?:^|;\s*)_xsrf=([^;]+)/);
    const headers = {'Content-Type': 'application/json'};
    if (xsrfMatch) headers['X-XSRFToken'] = decodeURIComponent(xsrfMatch[1]);
    if (token) headers['Authorization'] = 'token ' + token;

    let termName = window.__agwTermName;
    let isNew = false;
    if (!termName) {
      const resp = await fetch(baseUrl + 'api/terminals', {method: 'POST', headers, credentials: 'same-origin'});
      if (!resp.ok) throw new Error('Jupyter /api/terminals HTTP ' + resp.status);
      const data = await resp.json();
      termName = data.name;
      window.__agwTermName = termName;
      isNew = true;
    }

    // UTF-8 -> Base64，彻底杜绝终端回显与多行引号转义问题
    const bytes = new TextEncoder().encode(cmd);
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    const b64 = btoa(bin);

    const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const q = token ? ('?token=' + encodeURIComponent(token)) : '';
    const wsUrl = wsProto + '//' + location.host + baseUrl + 'terminals/websocket/' + encodeURIComponent(termName) + q;
    const uid = Math.random().toString(36).slice(2, 10);
    const startTag = '__AGW_OUT_' + uid + '__';
    const endTag = '__AGW_DONE_' + uid + '__:';

    return await new Promise((resolve, reject) => {
      let buf = '';
      let settled = false;
      const ws = new WebSocket(wsUrl);
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          window.__agwTermName = null;
          try { ws.send(JSON.stringify(['stdin', '\x03\r'])); } catch (e) {}
          try { ws.close(); } catch (e) {}
          reject(new Error('Jupyter 终端命令响应超时'));
        }
      }, timeoutMs);

      ws.onopen = () => {
        const runStep = (lineStr, doneMarker) => new Promise((resStep) => {
          let sBuf = '';
          const onMsg = (ev) => {
            try {
              const msg = JSON.parse(ev.data);
              if (msg[0] === 'stdout') {
                sBuf += msg[1];
                const cl = sBuf.replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '');
                if (cl.indexOf(doneMarker) !== -1) {
                  ws.removeEventListener('message', onMsg);
                  resStep();
                }
              }
            } catch (e) {}
          };
          ws.addEventListener('message', onMsg);
          ws.send(JSON.stringify(['stdin', lineStr + '\r']));
        });

        const sendCmd = async () => {
          // 单行总长 <= 3500 字节时直接单条指令发送（最快且避免 readline 多行切换吞字符）；
          // 超长指令逐段等待回执后再发下一段，彻底杜绝 4095 字节 PTY 溢出与多行并发丢字。
          if (b64.length <= 3800) {
            const line = `printf '\\n__AGW_%s__\\n' 'OUT_${uid}'; printf '%s' '${b64}' | base64 -d | bash; printf '\\n__AGW_%s__:%d\\n' 'DONE_${uid}' $?\r`;
            ws.send(JSON.stringify(['stdin', line]));
          } else {
            const tmpFile = `/tmp/.agw_cmd_${uid}.b64`;
            await runStep(`: > ${tmpFile}; printf '__AGW_%s__\\n' 'S0_${uid}'`, `__AGW_S0_${uid}__`);
            let idx = 0;
            for (let off = 0; off < b64.length; off += 1500) {
              idx += 1;
              const part = b64.slice(off, off + 1500);
              await runStep(`printf '%s' '${part}' >> ${tmpFile}; printf '__AGW_%s__\\n' 'S${idx}_${uid}'`, `__AGW_S${idx}_${uid}__`);
            }
            ws.send(JSON.stringify(['stdin', `printf '\\n__AGW_%s__\\n' 'OUT_${uid}'; base64 -d ${tmpFile} | bash; __rc=$?; rm -f ${tmpFile}; printf '\\n__AGW_%s__:%d\\n' 'DONE_${uid}' $__rc\r`]));
          }
        };
        if (isNew) {
          setTimeout(sendCmd, 300);
        } else {
          sendCmd();
        }
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg[0] === 'stdout') {
            buf += msg[1];
            const clean = buf.replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '').replace(/\x1b\][^\x07]*\x07/g, '');
            const sIdx = clean.indexOf(startTag);
            if (sIdx === -1) return;
            const afterStart = clean.slice(sIdx + startTag.length);
            const re = new RegExp(endTag + '(\\d+)');
            const m = afterStart.match(re);
            if (m && !settled) {
              settled = true;
              clearTimeout(timer);
              try { ws.close(); } catch (e) {}
              resolve({rc: parseInt(m[1], 10), out: afterStart.split(endTag)[0]});
            }
          }
        } catch (e) {}
      };
      ws.onerror = () => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          window.__agwTermName = null;
          reject(new Error('Jupyter 终端 WebSocket 连接断开'));
        }
      };
    });
  };

  // 同一标签页内串行执行命令，避免采样与测峰扫描并发混流
  const prev = window.__agwQueue || Promise.resolve();
  const next = prev.catch(() => {}).then(runOnce);
  window.__agwQueue = next;
  return await next;
}
"""


class JupyterTerminalSampler(Sampler):
    def __init__(self, cfg: SamplerCfg, web_platform):
        self.cfg = cfg
        self.web = web_platform
        self._tabs: dict[str, object] = {}

    def _get_tab(self, req: RequestInfo):
        tab = self._tabs.get(req.name)
        if tab is not None:
            try:
                if not tab.is_closed():
                    return tab
            except Exception:
                pass
        tab = self.web.open_jupyter_tab(req)
        self._tabs[req.name] = tab
        return tab

    def run(self, req: RequestInfo, command: str, timeout_s: int = 30) -> tuple[int, str]:
        tab = self._get_tab(req)
        res = tab.evaluate(_JS_EXEC_IN_JUPYTER, {"cmd": command, "timeoutMs": int(timeout_s * 1000)})
        return int(res["rc"]), str(res["out"])

    def sample(self, req: RequestInfo) -> ContainerSample:
        now = time.time()
        try:
            rc, out = self.run(req, smi.SMI_COMMAND, timeout_s=self.cfg.timeout_s)
        except Exception as e:  # noqa: BLE001
            old = self._tabs.pop(req.name, None)
            if old:
                try:
                    old.close()
                except Exception:
                    pass
            return ContainerSample(False, now, error=f"Jupyter 终端采样失败：{e}")
        return smi.parse(out, sampled_at=now, tolerance_mib=self.cfg.hidden_usage_tolerance_mib)

    def close_instance(self, name: str) -> None:
        old = self._tabs.pop(name, None)
        if old:
            try:
                old.close()
            except Exception:
                pass

    def close(self):
        for tab in list(self._tabs.values()):
            try:
                tab.close()
            except Exception:
                pass
        self._tabs.clear()
