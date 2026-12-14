# Space Intelligence 3D — integrated local website

## Start on your own laptop

Install Python 3.10+ (64-bit). In this extracted folder open Terminal / PowerShell:

    python -m pip install -r requirements.txt
    python server.py

Open http://localhost:8000 in Chrome or Edge. Windows may use `py` instead of `python`.

**Do not use `python -m http.server`** for this version: that serves the 3D website but does not enable the chatbot API.

## Features

- 3D Earth with online photographic texture (stylized fallback if the image fails)
- Search NORAD ID or encounter ID; select and follow a highlighted satellite with a procedural 3D spacecraft model and name labels
- Historical encounter details and SGP4 propagation from archived October 2026 TLE catalog
- Chatbot connected to existing local Python backend and XGBoost artifacts
- Basic collision-intent response, with clear historical-data limitations

## Important limitations

Satellite 3D models are generic representations, **not verified CAD models of each spacecraft**. Satellite positions are computed from **archived** TLEs, not live measurements; positions far from the TLE epoch can be inaccurate. Historical conjunction data cannot be recreated accurately from a later catalog. Satellite dimensions and separation are not to scale. The application does not confirm or forecast collisions.

Internet is required for the Three.js and satellite.js libraries and the optional Earth texture. General AI responses require an optional GROQ_API_KEY in a local `.env` file (never upload or publish that file). Dataset lookup and ML predictions work without a Groq key.

If port 8000 is occupied, stop the other server using Ctrl+C before starting this one.
