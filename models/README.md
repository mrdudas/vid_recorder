# Modellek

- `face_detector.tflite` (BlazeFace, rövid hatótáv, 128×128) és `face_landmarks_detector.tflite` (archáló, 478 pont szemekkel és íriszekkel, 256×256): a MediaPipe Face Landmarker (`face_landmarker.task`, float16, 2023-05) két modellje, változatlanul.
- Forrás: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
- Licenc: Apache 2.0 (Google MediaPipe). Modellkártya: https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf és https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf
- A program a fájlokat a binárisba fordítja (`include_bytes!`), és a saját hálófuttatójával (`src/nn.rs`) futtatja a GPU-n.
