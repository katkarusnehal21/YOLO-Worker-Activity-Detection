# VisionAI - Professional YOLO26 Pose Estimation UI

## Features
- Professional Streamlit dashboard layout
- Upload JPG, JPEG, PNG, WEBP or BMP image
- YOLO26 pose estimation
- Visualise detected skeleton and 17 COCO keypoints
- Person-wise visible keypoint summary
- Keypoint coordinates and confidence table
- Download annotated image and keypoint CSV

## Run on Windows
1. Extract this ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal in that folder.
4. (Recommended) Create a virtual environment:

   `py -m venv .venv`

   `.venv\\Scripts\\activate`

5. Install dependencies:

   `pip install -r requirements.txt`

6. Start the app:

   `python -m streamlit run app.py`

The browser will open the dashboard. Upload an image and click **Analyse pose**.

## Notes
- On first run, Ultralytics may download `yolo26n-pose.pt`; internet access is required.
- The posture hint is a basic geometric estimate only. It does not classify welding, cutting, machine operation or other work activities.
- Keypoint confidence is a per-keypoint score, not overall model accuracy.
