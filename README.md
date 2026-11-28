# Readmission Threshold Lab — Module 14
James Jobczynski | Individual (excused from paired in-class exercise)

## Publish (no build required)
1. Extract the ZIP. Create a public GitHub repository named `readmission-threshold-lab`.
2. Upload the contents of this folder (not the enclosing folder) to the repository, or use git commands below.
3. In Settings → Pages, choose Deploy from a branch, `main`, `/docs`, Save.
4. Wait for deployment and open https://jobczynski1295.github.io/readmission-threshold-lab/ (expected URL, not yet deployed).
5. In a WebGPU-capable browser on your Mac, click Enable chat, wait for loading, ask the three required questions, and record actual answers in evidence/chatbot_testing.md. Review and revise the guide/prompt if unsupported claims appear. Submit the verified website URL only.

```sh
cd ~/Downloads/readmission-threshold-lab
git init -b main
git add .
git commit -m "Complete Module 14 readmission exhibit"
git remote add origin https://github.com/Jobczynski1295/readmission-threshold-lab.git
git push -u origin main
```

## Preview
Open docs/index.html or run `python3 -m http.server 8000 --directory docs` and visit http://localhost:8000. Chat requires network access to download model assets and a compatible WebGPU device. The dashboard itself has no external dependencies.

## Reproduce model
`python -m pip install -r requirements.txt` then `python model/train.py /path/to/original-dataset.zip`. Original public dataset is not redistributed here; obtain it from https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008. The script regenerates the trained model, metrics and aggregate threshold counts. Only integer-percent threshold aggregates and one example without identifiers are published. No patient identifiers are included. The joblib file should only be loaded from a trusted source.

## Review status
Model trained and patient split overlap checked. Dashboard uses actual test scores aggregated into integer-percent bins. Chat integration implemented but browser inference and required question answers remain unverified. No deployment performed. Architecture and 50% reference threshold were chosen for teaching, not optimized on test data. AI assisted with code, analysis and documentation; review before submission.
