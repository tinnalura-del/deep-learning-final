# Recycling Sorter — Live Camera

## Project overview
A browser-based waste classification demonstration. With permission, the browser accesses the device camera, samples live video frames, and sends them to a Flask API. A MobileNetV3-Small model returns a predicted waste class, confidence score, and general disposal guidance.

## Live demonstration
https://recycling-sorter-live-camera.onrender.com

## Source code
https://github.com/tinnalura-del/deep-learning-final/tree/main/live-camera

## Components
- `app.py`: Flask web application, health endpoint, and camera-frame prediction endpoint.
- `inference.py`: MobileNetV3-Small checkpoint loading, preprocessing, inference, and disposal guidance.
- `templates/index.html`: Responsive camera interface and continuous frame capture.
- `requirements.txt`: Python dependencies.

## Workflow
1. Open the live demonstration over HTTPS.
2. Select **Start live camera** and grant camera permission.
3. Place one waste item in the centre of the frame under good lighting.
4. The browser samples a frame approximately every 1.4 seconds and sends it to `POST /predict`.
5. The server preprocesses the frame and runs the classifier on CPU.
6. The interface displays the predicted class, confidence, and general disposal guidance.

## API endpoints
- `GET /`: Web interface.
- `GET /health`: Application and model-loading status.
- `POST /predict`: Accepts JSON containing a base64-encoded camera image.

## Evaluation and limitations
The confidence value is a softmax model score, not a measured probability of correctness. A verified held-out evaluation report is not included with the deployment files, so no test accuracy or per-class performance is claimed here. A formal evaluation should use a separate labelled test set and report accuracy, precision, recall, macro-F1, and a confusion matrix.

Predictions depend on the classes represented in the checkpoint. Mixed, occluded, reflective, or poorly lit items may be misclassified. Disposal rules vary by local authority, so users should check local guidance. Camera frames are processed for prediction and are not intentionally stored by this application.

## Deployment
Hosted on Render using Python, dependencies from `requirements.txt`, and Gunicorn.
