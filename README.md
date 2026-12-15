# LOOPMIND — Circular Design Intelligence

LOOPMIND helps people explore practical second-life uses for materials they already have. It uses Ollama to propose designs and draft blueprints. People remain responsible for selecting, testing and verifying every suggestion.

## Run on Windows

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
4. Install Ollama and pull a model, for example:
    to install ollama -
     irm https://ollama.com/install.ps1 | iex
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
5. Make sure Ollama is running, then start the app:
   ```powershell
   python -m streamlit run app.py
   ```
6. In the app sidebar, make sure the model name matches `ollama list`, then use **Check AI connection**.

## Features

- Material-to-need matching with three AI-generated design concepts.
- AI blueprint generation with materials, tools, steps, safety checks and limitations.
- Programmatic schematic illustration that can be downloaded as PNG.
- Local Impact Ledger with charts based only on team-verified entries.
- Ethics and Human–AI Collaboration information.

## Important limitations

- The concept illustration is a programmatic schematic, not an AI-generated photograph or a scale engineering drawing.
- AI-generated advice may be incorrect. Check material suitability and safety before building.
- No carbon, water or waste savings are claimed unless measured separately by the team.
- Impact records are saved to `loopmind_data.json` on the computer running the app.
- Ollama defaults to `http://localhost:11434`. Set `OLLAMA_BASE_URL` to use another Ollama endpoint.

## Optional: Community Cloud UI + Ollama on your PC

The Streamlit Community Cloud server cannot use `localhost` to reach your PC. To keep Ollama on your PC while hosting the UI on Community Cloud:

1. Deploy this repository to Streamlit Community Cloud.
2. On your PC, run Ollama and install the selected model. Keep Ollama bound to localhost; do not open port 11434 on your router or firewall.
3. Install `cloudflared`, create a named Cloudflare Tunnel, and add a **published application** route for a hostname such as `ollama.example.com` pointing to `http://localhost:11434`.
4. In Cloudflare Zero Trust, protect that hostname with an Access **Service Auth** policy. Create a service token for the Community Cloud app. Do not make the Ollama hostname publicly accessible without Access.
5. In the Streamlit app settings, add these secrets (replace the URL and credentials with your actual values):

   ```toml
   OLLAMA_BASE_URL = "https://ollama.example.com"
   CF_ACCESS_CLIENT_ID = "your-service-token-client-id"
   CF_ACCESS_CLIENT_SECRET = "your-service-token-client-secret"
   ```

6. In the app sidebar, choose the installed model and select **Check AI connection**.

The PC must stay powered on, connected to the internet, with Ollama and `cloudflared` running. Community Cloud serves the interface; prompts go from Community Cloud through the Access-protected tunnel to Ollama on the PC. The local Impact Ledger file is stored on the app server in this deployment, so it should not be treated as durable shared storage.

Keep the service token only in Streamlit's Secrets settings. If it is exposed, revoke it in Cloudflare and create a replacement. Never commit secrets to Git.
