# Recycling Sorter — corrected ResNet-18 deployment

## Important model file

Put your REAL trained checkpoint here:

`model/recycling_sorter_resnet18_best.pth`

It must be the ResNet-18 checkpoint exported by your training notebook and contain:
- `architecture`: `resnet18`
- `model_state_dict`
- `class_names`
- optional `input_size` (defaults to 224 x 224)
- optional `normalization` (defaults to ImageNet RGB mean/std)

Do not upload `config.json` renamed as a `.pth` file. Do not upload a Git LFS pointer; upload the actual binary model file.

## GitHub project layout

```text
recycling-sorter/
├── app.py
├── inference.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── model/
    └── recycling_sorter_resnet18_best.pth
```

## Render settings

- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app --workers 1 --threads 1 --timeout 600 --access-logfile - --error-logfile -`
- Keep one worker on a small instance; each worker loads its own copy of the model.

After deploying, open `/health`. It should return JSON with `status: ok`, `model_loaded: true`, `architecture: resnet18`, and `device: cpu`.

## Deploy steps

1. Replace the old `app.py`, `inference.py`, `requirements.txt`, and `templates/index.html` with these files.
2. Add the actual `.pth` file to the `model/` folder.
3. Commit and push the changes to the GitHub repository connected to Render.
4. In Render, confirm the Start Command above and deploy.
5. Test `/health`, then open the homepage, start the camera, capture one item, and classify it.

## Notes

- The app loads the model once when the Gunicorn worker starts.
- CPU thread counts are limited to reduce overhead on small instances.
- A longer timeout can help with slow first requests, but it does not solve an out-of-memory crash. If Render still kills the worker, the instance may not have enough RAM for the checkpoint/runtime; check the new logs and consider a larger instance or a smaller model.
- The HTML says ResNet-18 because this version is configured for the ResNet-18 checkpoint described by the supplied README/config. If your actual `.pth` file is MobileNetV3 or another architecture, do not use this version until the checkpoint architecture is confirmed.
