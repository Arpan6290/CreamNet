<<<<<<< HEAD
# CreamNet
=======
# LANTERN / CREAM-Net (Deployable Copy)

Standalone deployment copy of the LANTERN Streamlit app (`cream_net/app.py`).

## Deploy to Streamlit Community Cloud

1. Create a new GitHub repository and push this folder to it (note: `checkpoints/best.pt` is gitignored because it is 242 MB, which exceeds GitHub's 100 MB file limit).
2. In your new GitHub repository, create a **Release** (e.g. tag `v1.0`) and upload `checkpoints/best.pt` as a release asset.
3. Go to [share.streamlit.io](https://share.streamlit.io) -> **New app**:
   - **Repository**: `<your-username>/<your-new-repo>`
   - **Branch**: `main`
   - **Main file path**: `cream_net/app.py`
   - **Advanced settings -> Python version**: `3.12`
   - **Advanced settings -> Secrets**:
     ```toml
     MODEL_URL = "https://github.com/<your-username>/<your-new-repo>/releases/download/v1.0/best.pt"
     ```
4. Click **Deploy**. On first startup, the app downloads `best.pt` once and caches the loaded model in memory.

## Run Locally

```bash
streamlit run cream_net/app.py
```
>>>>>>> 8a19fc8 (Initial deployable LANTERN Streamlit app)
