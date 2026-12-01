# Space Engineers Signal Intel

Client-side tools for **Space Engineers** PVP intel: log **Strong Unknown Signals** and **Jump Signatures**, estimate **static base locations** with **20–90 km shell voting**, track **NPC / economy stations**, and explore an **interactive 3D map**.

> Not a cheat for server-wide omniscience — it only uses GPS markers you (or your group) collect in-game.

## Features

- **Shell voting** — each Strong Unknown Signal votes for all space 20–90 km away; peaks are the best static-activity candidates (more accurate than averaging signal positions)
- **Jump signature** bonus near peaks
- **NPC station list** — mark traders/economy NPCs over time so peaks near them are suppressed
- **Interactive 3D map** (Plotly) — planets, SUS, jumps, NPCs, vote peaks
- **GPS import** — paste vanilla `GPS:name:x:y:z:` lines
- **Auto-install** — first run installs `streamlit`, `plotly`, `pandas`, `numpy` if needed

## Quick start

```bash
python se_signal_intel.py
```

That will:

1. Install missing packages (same Python you used to launch)
2. Start Streamlit and open the app in your browser

### Manual (optional)

```bash
python -m pip install streamlit plotly pandas numpy
python -m streamlit run se_signal_intel.py
```

**Windows tip:** if Plotly is installed but the app still says it is missing, always launch with:

```powershell
python -m streamlit run se_signal_intel.py
```

or simply:

```powershell
python se_signal_intel.py
```

so pip and Streamlit share the same interpreter.

## How shell voting works

A Strong Unknown Signal at position **S** means a player was somewhere on a thick spherical shell:

`20 km ≤ distance(player, S) ≤ 90 km`

One signal is a huge region. Many signals from the same activity area **overlap**. Shell voting scores a 3D grid by how many shells cover each cell. **High-score peaks** are the most likely places a static player/base was.

This is more accurate than clustering the signal markers themselves (signals sit *on* the shell, not at the base).

## Workflow

1. In game, copy GPS for **Strong Unknown Signal** / **Jump Signature** markers
2. Paste into the sidebar → **Add signal(s)**
3. When you identify an **NPC / economy station**, add it under **NPC stations**
4. Inspect **Shell-vote base candidates** and copy peak GPS
5. Use the **3D map** to verify peaks are not on NPC markers

Data is stored next to the script:

| File | Purpose |
|------|---------|
| `se_signals.json` | Logged signals |
| `se_npc_stations.json` | NPC / economy stations |

## Requirements

- Python 3.9+ recommended (3.10–3.12 ideal)
- Network on first run (package install)

## Related

This logic pairs with the in-game **Combat Toolkit** client plugin (SIGINT / radar). The Streamlit app is for offline / group analysis of exported GPS logs.

## License

Use freely for your own servers and groups. No warranty — Space Engineers GPS and spawn rules can change with game updates.

## Disclaimer

Intended for situational awareness with data **you already have**. Respect server rules and other players.
