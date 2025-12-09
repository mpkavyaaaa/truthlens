TruthLens – Web + Backend + Eval Skeleton
=======================================

This ZIP contains:

- backend/
    FastAPI backend with a single deepfake face detector model
    (dima806/deepfake_vs_real_image_detection via Hugging Face Transformers).

- frontend/
    Simple but clean HTML/CSS/JS UI that talks to the backend at http://localhost:8000.

- evaluation/
    - real/:     sample placeholder images labeled as "real-like"
    - fake/:     sample placeholder images labeled as "fake-like"
    - eval.py:   script that sends all images in real/ and fake/ to the backend
                 and prints accuracy metrics.

IMPORTANT:
---------
The images in evaluation/real and evaluation/fake are NOT real human faces;
they are just colored demo images so the script runs out of the box.

To get meaningful accuracy numbers, REPLACE those images with your own:

- Put real human face photos into evaluation/real
- Put AI-generated / deepfake faces into evaluation/fake

Then run eval.py again.

How to run the backend:
-----------------------
1. cd backend
2. python3 -m venv .venv
3. source .venv/bin/activate  (on Windows: .venv\Scripts\activate)
4. pip install -r requirements.txt
5. python -m uvicorn app:app --host 0.0.0.0 --port 8000

How to run the frontend:
------------------------
1. cd frontend
2. python3 -m http.server 4173
3. Open http://localhost:4173 in your browser

How to run evaluation:
----------------------
1. Make sure backend is running on http://localhost:8000
2. cd evaluation
3. python3 eval.py

You will see an accuracy summary for your eval images.
