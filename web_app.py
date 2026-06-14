from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

from demo import run_demo
from visualize import build_gif


APP_DIR = Path(__file__).resolve().parent
RUNS_DIR = APP_DIR / "outputs" / "web_runs"


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GA Network Search Demo</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f3ee;
      --panel: #ffffff;
      --line: #ded8ce;
      --text: #222426;
      --muted: #6f6a62;
      --accent: #287e68;
      --accent-dark: #1d654f;
      --danger: #aa4f3f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    main {
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr);
      min-height: 100vh;
    }
    aside {
      border-right: 1px solid var(--line);
      background: #fbfaf7;
      padding: 22px;
    }
    h1 {
      margin: 0 0 18px;
      font-size: 22px;
      letter-spacing: 0;
    }
    form {
      display: grid;
      gap: 14px;
    }
    label {
      display: grid;
      gap: 6px;
      font-size: 13px;
      font-weight: 650;
      color: #343230;
    }
    input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px 10px;
      background: #ffffff;
      color: var(--text);
      font: inherit;
    }
    input:focus {
      border-color: var(--accent);
      outline: 2px solid rgba(40, 126, 104, 0.18);
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    button {
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 10px 12px;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
      transition: transform 120ms ease, background 120ms ease;
    }
    button:disabled {
      cursor: wait;
      opacity: 0.62;
    }
    button:not(:disabled):hover {
      transform: translateY(-1px);
    }
    .primary {
      background: var(--accent);
      color: #ffffff;
    }
    .primary:hover { background: var(--accent-dark); }
    .secondary {
      background: #ece7df;
      color: #282522;
      border-color: #ddd4c8;
    }
    .actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 4px;
    }
    .stage {
      padding: 22px;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 14px;
    }
    .toolbar {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 14px;
      align-items: center;
    }
    .status {
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 11px 13px;
      min-height: 45px;
      color: var(--muted);
      font-size: 14px;
    }
    .viewer {
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      gap: 12px;
      min-height: 0;
    }
    .tabs {
      display: inline-flex;
      gap: 6px;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 5px;
      width: max-content;
    }
    .tab-button {
      background: transparent;
      color: #3b3732;
      border-color: transparent;
      padding: 8px 11px;
    }
    .tab-button.active {
      background: var(--accent);
      color: #ffffff;
    }
    .frame-wrap {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      min-height: 460px;
      display: grid;
      place-items: center;
      overflow: hidden;
    }
    .frame-wrap img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .empty {
      color: var(--muted);
      font-weight: 650;
    }
    .scrubber {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 13px;
      display: grid;
      grid-template-columns: auto minmax(0, 1fr) auto;
      align-items: center;
      gap: 12px;
    }
    .scrubber input {
      padding: 0;
      accent-color: var(--accent);
    }
    .links {
      display: flex;
      gap: 10px;
      align-items: center;
      justify-content: end;
      flex-wrap: wrap;
    }
    a {
      color: var(--accent-dark);
      font-weight: 750;
      text-decoration: none;
    }
    a:hover { text-decoration: underline; }
    .error { color: var(--danger); }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
      aside { border-right: none; border-bottom: 1px solid var(--line); }
      .toolbar { grid-template-columns: 1fr; }
      .links { justify-content: start; }
      .frame-wrap { min-height: 320px; }
    }
  </style>
</head>
<body>
  <main>
    <aside>
      <h1>GA Network Search</h1>
      <form id="config-form">
        <div class="row">
          <label>Generations
            <input name="generations" type="number" min="1" max="50" value="10">
          </label>
          <label>Population
            <input name="population" type="number" min="4" max="120" value="20">
          </label>
        </div>
        <div class="row">
          <label>Crossover Rate
            <input name="crossover_rate" type="number" min="0" max="1" step="0.01" value="0.90">
          </label>
          <label>Mutation Rate
            <input name="mutation_rate" type="number" min="0" max="1" step="0.01" value="0.50">
          </label>
        </div>
        <div class="row">
          <label>Fitness Epochs
            <input name="fitness_epochs" type="number" min="1" max="20" value="5">
          </label>
          <label>Seed
            <input name="seed" type="number" min="0" max="999999" value="410">
          </label>
        </div>
        <div class="row">
          <label>GIF FPS
            <input name="fps" type="number" min="1" max="12" value="5">
          </label>
          <label>Render Every
            <input name="render_every" type="number" min="1" max="10" value="1">
          </label>
        </div>
        <label>Preview Speed <span id="preview-speed-label">7 FPS</span>
          <input name="preview_speed" type="range" min="1" max="24" value="7">
        </label>
        <div class="actions">
          <button id="run-button" class="primary" type="submit">Run Search</button>
          <button id="gif-button" class="secondary" type="button" disabled>Export GIF</button>
        </div>
      </form>
    </aside>
    <section class="stage">
      <div class="toolbar">
        <div id="status" class="status">Ready.</div>
        <div class="links">
          <a id="frame-link" href="#" target="_blank" hidden>Open frame</a>
          <a id="gif-link" href="#" target="_blank" hidden>Open GIF</a>
        </div>
      </div>
      <div class="viewer">
        <div class="tabs" role="tablist" aria-label="Visualization views">
          <button id="network-tab" class="tab-button active" type="button">Network</button>
          <button id="edge-tab" class="tab-button" type="button">Edge Functions</button>
          <button id="gif-tab" class="tab-button" type="button" hidden>GIF</button>
        </div>
        <div class="frame-wrap">
          <div id="empty" class="empty">Run a search to render the network.</div>
          <img id="frame" alt="GA network visualization frame" hidden>
        </div>
        <div class="scrubber">
          <button id="play-button" class="secondary" type="button" disabled>Play</button>
          <input id="frame-range" type="range" min="0" max="0" value="0" disabled>
          <span id="frame-count">0 / 0</span>
        </div>
      </div>
    </section>
  </main>
  <script>
    const form = document.querySelector("#config-form");
    const statusBox = document.querySelector("#status");
    const runButton = document.querySelector("#run-button");
    const gifButton = document.querySelector("#gif-button");
    const playButton = document.querySelector("#play-button");
    const range = document.querySelector("#frame-range");
    const frame = document.querySelector("#frame");
    const empty = document.querySelector("#empty");
    const frameCount = document.querySelector("#frame-count");
    const frameLink = document.querySelector("#frame-link");
    const gifLink = document.querySelector("#gif-link");
    const previewSpeedInput = document.querySelector("input[name='preview_speed']");
    const previewSpeedLabel = document.querySelector("#preview-speed-label");
    const networkTab = document.querySelector("#network-tab");
    const edgeTab = document.querySelector("#edge-tab");
    const gifTab = document.querySelector("#gif-tab");

    let currentRun = null;
    let frames = [];
    let edgeFunctions = [];
    let frameLinks = [];
    let edgeFunctionLinks = [];
    let gifSource = "";
    let activeView = "network";
    let frameIndex = 0;
    let timer = null;

    function previewFps() {
      return Math.max(1, Number(new FormData(form).get("preview_speed")) || 7);
    }

    function formPayload() {
      const data = new FormData(form);
      const payload = {};
      for (const [key, value] of data.entries()) {
        payload[key] = Number(value);
      }
      return payload;
    }

    function setStatus(message, isError = false) {
      statusBox.textContent = message;
      statusBox.classList.toggle("error", isError);
    }

    function currentSources() {
      if (activeView === "gif") return frames;
      return activeView === "edge" ? edgeFunctions : frames;
    }

    function currentLinks() {
      if (activeView === "edge") return edgeFunctionLinks;
      return frameLinks;
    }

    function showFrame(index) {
      const sources = currentSources();
      if (!sources.length) return;
      frameIndex = Math.max(0, Math.min(index, sources.length - 1));
      const src = sources[frameIndex];
      const links = currentLinks();
      frame.src = src;
      frame.hidden = false;
      empty.hidden = true;
      range.value = String(frameIndex);
      frameCount.textContent = `${frameIndex + 1} / ${sources.length}`;
      frameLink.href = links[frameIndex] || src;
      frameLink.textContent =
        activeView === "gif" ? "Open frame" :
        activeView === "edge" ? "Open edge functions" :
        "Open frame";
      frameLink.hidden = false;
    }

    function setActiveView(view) {
      if (view === "gif" && !gifSource) view = "network";
      activeView = view;
      networkTab.classList.toggle("active", view === "network");
      edgeTab.classList.toggle("active", view === "edge");
      gifTab.classList.toggle("active", view === "gif");
      const sources = currentSources();
      range.max = String(Math.max(0, sources.length - 1));
      range.disabled = sources.length <= 1;
      playButton.disabled = sources.length <= 1;
      if (sources.length) {
        showFrame(Math.min(frameIndex, sources.length - 1));
      } else {
        frame.hidden = true;
        frame.removeAttribute("src");
        empty.hidden = false;
        range.value = "0";
        frameCount.textContent = "0 / 0";
        frameLink.hidden = true;
      }
    }

    function stopPlayback() {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      playButton.textContent = "Play";
    }

    function startPlayback() {
      const sources = currentSources();
      if (sources.length <= 1 || timer) return;
      playButton.textContent = "Pause";
      const step = () => {
        if (!timer) return;
        const current = currentSources();
        if (current.length <= 1) {
          stopPlayback();
          return;
        }
        showFrame((frameIndex + 1) % current.length);
        timer = setTimeout(() => requestAnimationFrame(step), 1000 / previewFps());
      };
      timer = setTimeout(() => requestAnimationFrame(step), 1000 / previewFps());
    }

    function updatePreviewSpeedLabel() {
      previewSpeedLabel.textContent = `${previewFps()} FPS`;
    }

    function releaseCachedFrames() {
      for (const src of [...frames, ...edgeFunctions]) {
        if (src.startsWith("blob:")) URL.revokeObjectURL(src);
      }
    }

    async function preloadImage(url) {
      const response = await fetch(url, { cache: "force-cache" });
      if (!response.ok) throw new Error(`Could not preload ${url}`);
      const blob = await response.blob();
      const objectUrl = URL.createObjectURL(blob);
      const image = new Image();
      image.src = objectUrl;
      try {
        if (image.decode) {
          await image.decode();
        } else {
          await new Promise((resolve, reject) => {
            image.onload = resolve;
            image.onerror = reject;
          });
        }
      } catch (error) {
        URL.revokeObjectURL(objectUrl);
        throw error;
      }
      return objectUrl;
    }

    async function preloadImages(urls, label) {
      const loaded = [];
      for (let index = 0; index < urls.length; index += 1) {
        setStatus(`Preloading ${label} ${index + 1}/${urls.length} for smooth public playback...`);
        loaded.push(await preloadImage(urls[index]));
      }
      return loaded;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      stopPlayback();
      runButton.disabled = true;
      gifButton.disabled = true;
      playButton.disabled = true;
      gifLink.hidden = true;
      gifSource = "";
      gifTab.hidden = true;
      frame.hidden = true;
      frame.removeAttribute("src");
      empty.hidden = false;
      range.disabled = true;
      range.value = "0";
      range.max = "0";
      frameCount.textContent = "0 / 0";
      frameLink.hidden = true;
      releaseCachedFrames();
      frames = [];
      edgeFunctions = [];
      frameLinks = [];
      edgeFunctionLinks = [];
      frameIndex = 0;
      setActiveView("network");
      setStatus("Running search and rendering frames...");

      try {
        const response = await fetch("/api/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(formPayload())
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Run failed.");

        currentRun = result.run_id;
        frameLinks = result.frames;
        edgeFunctionLinks = result.edge_functions || [];
        frames = await preloadImages(frameLinks, "network frames");
        edgeFunctions = await preloadImages(edgeFunctionLinks, "edge-function frames");
        frameIndex = frames.length - 1;
        range.min = "0";
        setActiveView(activeView);
        gifButton.disabled = false;
        showFrame(frameIndex);
        setStatus(`Run complete. Best validation loss ${result.best_loss.toFixed(4)} with ${frames.length} preloaded frames.`);
      } catch (error) {
        setStatus(error.message, true);
      } finally {
        runButton.disabled = false;
      }
    });

    range.addEventListener("input", () => {
      stopPlayback();
      showFrame(Number(range.value));
    });

    networkTab.addEventListener("click", () => {
      stopPlayback();
      setActiveView("network");
    });

    edgeTab.addEventListener("click", () => {
      stopPlayback();
      setActiveView("edge");
    });

    gifTab.addEventListener("click", () => {
      stopPlayback();
      setActiveView("gif");
    });

    playButton.addEventListener("click", () => {
      if (!currentSources().length) return;
      if (timer) {
        stopPlayback();
        return;
      }
      startPlayback();
    });

    previewSpeedInput.addEventListener("input", () => {
      updatePreviewSpeedLabel();
      if (timer) {
        stopPlayback();
        playButton.click();
      }
    });

    updatePreviewSpeedLabel();

    gifButton.addEventListener("click", async () => {
      if (!currentRun) return;
      gifButton.disabled = true;
      setStatus("Exporting GIF...");
      try {
        const response = await fetch("/api/export_gif", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run_id: currentRun, fps: Number(new FormData(form).get("fps")) })
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "GIF export failed.");
        gifSource = `${result.gif}?v=${Date.now()}`;
        gifTab.hidden = false;
        gifLink.href = gifSource;
        gifLink.hidden = false;
        frameIndex = 0;
        setActiveView("gif");
        startPlayback();
        setStatus("GIF exported. The GIF tab plays cached frames in exact order; Open GIF opens the exported file.");
      } catch (error) {
        setStatus(error.message, true);
      } finally {
        gifButton.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_summary: dict | None = None


class RequestHandler(BaseHTTPRequestHandler):
    state = AppState()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path.startswith("/runs/"):
            self._serve_run_file(parsed.path)
            return

        self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/run":
            self._handle_run()
            return
        if parsed.path == "/api/export_gif":
            self._handle_export_gif()
            return
        self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _handle_run(self) -> None:
        try:
            payload = self._read_json()
            run_id = f"run_{int(time.time() * 1000)}"
            output_dir = RUNS_DIR / run_id

            args = SimpleNamespace(
                generations=_int(payload, "generations", 10, 1, 50),
                population=_int(payload, "population", 20, 4, 120),
                seed=_int(payload, "seed", 410, 0, 999_999),
                fps=_int(payload, "fps", 5, 1, 12),
                render_every=_int(payload, "render_every", 1, 1, 10),
                output_dir=str(output_dir),
                gif_name="ga_network_search.gif",
                skip_gif=True,
                keep_frames=False,
                crossover_rate=_float(payload, "crossover_rate", 0.9, 0.0, 1.0),
                mutation_rate=_float(payload, "mutation_rate", 0.5, 0.0, 1.0),
                fitness_epochs=_int(payload, "fitness_epochs", 5, 1, 20),
                torch_threads=1,
                workers=4,
            )
            _, frames_dir, edge_functions_dir, best_loss = run_demo(args)
            frame_paths = sorted(frames_dir.glob("*.png"))
            edge_function_paths = sorted(edge_functions_dir.glob("*.png"))
            if not frame_paths:
                raise RuntimeError("No frames were rendered.")

            response = {
                "run_id": run_id,
                "frames": [f"/runs/{run_id}/frames/{path.name}" for path in frame_paths],
                "edge_functions": [
                    f"/runs/{run_id}/edge_functions/{path.name}"
                    for path in edge_function_paths
                ],
                "best_loss": best_loss,
            }
            with self.state.lock:
                self.state.latest_summary = response
            self._send_json(response)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def _handle_export_gif(self) -> None:
        try:
            payload = self._read_json()
            run_id = str(payload.get("run_id", "")).strip()
            if not run_id or "/" in run_id or "\\" in run_id:
                raise ValueError("Invalid run id.")

            fps = _int(payload, "fps", 5, 1, 12)
            run_dir = RUNS_DIR / run_id
            frames_dir = run_dir / "frames"
            frame_paths = sorted(frames_dir.glob("*.png"))
            if not frame_paths:
                raise FileNotFoundError("No frames found for this run.")

            gif_path = run_dir / "ga_network_search.gif"
            build_gif(frame_paths, gif_path, fps=fps)
            self._send_json({"gif": f"/runs/{run_id}/{gif_path.name}"})
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def _serve_run_file(self, request_path: str) -> None:
        relative = request_path.removeprefix("/runs/").strip("/")
        candidate = (RUNS_DIR / relative).resolve()
        root = RUNS_DIR.resolve()
        if not str(candidate).startswith(str(root)) or not candidate.exists() or not candidate.is_file():
            self._send_json({"error": "File not found."}, HTTPStatus.NOT_FOUND)
            return

        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        self._send_bytes(candidate.read_bytes(), content_type)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, data: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _int(payload: dict, key: str, default: int, minimum: int, maximum: int) -> int:
    value = int(payload.get(key, default))
    return max(minimum, min(maximum, value))


def _float(payload: dict, key: str, default: float, minimum: float, maximum: float) -> float:
    value = float(payload.get(key, default))
    return max(minimum, min(maximum, value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the GA Network Search web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    return parser.parse_args()


def warm_up_runtime() -> None:
    args = SimpleNamespace(
        generations=1,
        population=2,
        seed=410,
        fps=7,
        render_every=999,
        output_dir=str(RUNS_DIR / "_warmup"),
        gif_name="warmup.gif",
        skip_gif=True,
        keep_frames=False,
        crossover_rate=0.9,
        mutation_rate=0.5,
        fitness_epochs=1,
        torch_threads=1,
        workers=1,
    )
    try:
        run_demo(args)
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"GA Network Search web app running at {url}")
    threading.Thread(target=warm_up_runtime, daemon=True).start()
    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
