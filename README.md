# GA Network Search Demo

Standalone visualization demo for the GA-KAN paper pipeline.

The demo is independent from the GA-KAN repository. It only borrows the high-level idea:

- a fixed-length binary chromosome stores connection bits, 6 grid bits, and 2 depth bits
- chromosomes are decoded into KAN-like topologies with sparse 0/1 connection masks
- invalid topologies with no input-output path receive infinite loss
- fitness is the minimum validation loss after LBFGS training steps
- the next population is selected from parents plus offspring based on fitness
- frames are exported as PNG and stitched into a GIF

## Run

From the project root:

```bash
python ga_network_demo/demo.py
```

Output:

```text
ga_network_demo/outputs/frames/
ga_network_demo/outputs/ga_network_search.gif
```

## Web App

```bash
python ga_network_demo/web_app.py
```

Open:

```text
http://127.0.0.1:8765
```

That local URL only works on your machine.

## Public Share Link

To create a temporary public URL that other people can open:

```bash
python ga_network_demo/share_app.py
```

The script starts the local web app if needed, opens a Cloudflare quick tunnel,
then prints a URL like:

```text
https://example.trycloudflare.com
```

Send that public URL to others and keep the terminal open while sharing. Press
`Ctrl+C` in that terminal to stop the public link.

This exposes the demo to anyone who has the URL, so use it for short live demos.
The compute still runs on your machine.

If everyone is on the same Wi-Fi, a LAN-only option is:

```bash
python ga_network_demo/web_app.py --host 0.0.0.0 --port 8765
```

Then share:

```text
http://YOUR-LAN-IP:8765
```

In the web app:

- `Run Search` renders the network frames and preview.
- `Export GIF` creates the GIF only when clicked.
- The `Network` tab shows the decoded KAN topology during GA search.
- The `Edge Functions` tab shows the learned KAN edge functions for active edges.
- After `Export GIF`, the `GIF` tab appears and plays a cached frame preview in the same order as the GIF.
- `Open GIF` opens the actual exported GIF file.
- Public playback preloads rendered PNG frames into the browser first, so the player advances in exact frame order even over a tunnel.
- Paper GA parameters exposed in the UI: generations, population, crossover rate, mutation rate, and fitness epochs.
- Demo/output controls exposed in the UI: seed, FPS, and render interval.
- GIF export uses full-frame Pillow encoding at a browser-stable size; the UI caps GIF FPS at 12 to avoid dropped frames.
- Fixed paper settings: Iris dataset, maximal depth 4, 5 hidden neurons per hidden layer, maximal grid value 64, 6 grid bits, and 2 depth bits.
- The UI intentionally does not expose edge threshold, tournament size, density penalty, or target architecture because those are not part of the paper pipeline.
- The default UI values are a faster live-demo preset. To match Table II in the paper, set `Generations=20`, `Population=100`, `Crossover Rate=0.9`, `Mutation Rate=0.5`, and `Fitness Epochs=20`.
- A decoded width like `[4, 3]` is still a valid depth-1 KAN: one input-output KAN layer whose edges are learnable spline functions. It is not a plain linear layer.

## Useful Options

```bash
python ga_network_demo/demo.py --generations 10 --population 20 --fitness-epochs 5
python ga_network_demo/demo.py --generations 20 --population 100 --fitness-epochs 20
python ga_network_demo/demo.py --seed 123 --gif-name seed_123.gif
python ga_network_demo/demo.py --skip-gif
```

## What The GIF Shows

- Left: the best network found so far.
- Right top: population average fitness and best-so-far fitness.
- Right bottom: decoded architecture, active edge count, connectivity, and component scores.
- The separate `Edge Functions` tab shows learned KAN edge functions `phi_ij(x)` sampled after LBFGS fitness training.

The target network is hidden, so the GA appears to gradually discover a better topology.
