# Plant Disease Detector
A React Native mobile app that identifies plant diseases from leaf photos using an on-device TFLite model. Works fully offline — no internet connection required.
## Features
- **Camera & gallery** — take a photo or pick one from your library
- **On-device inference** — runs a TFLite model locally, no data leaves your phone
- **38 plant/disease classes** — covers common crops and diseases from the PlantVillage dataset
- **Top-3 predictions** — ranked by confidence with a visual bar for each
- **Entropy indicator** — shows how certain the model is about its diagnosis
- **30% confidence threshold** — low-confidence results are filtered out
## Tech Stack
| Layer | Technology |
|---|---|
| Framework | Expo SDK 55 / React Native 0.83 |
| ML runtime | `react-native-fast-tflite` 2.0 |
| Image processing | `expo-image-manipulator`, `jpeg-js` |
| Build & distribution | EAS Build |
## Getting Started
### Prerequisites
- Node.js 18+
- Expo CLI (`npm install -g expo-cli`)
- For iOS: Xcode + an Apple Developer account
- For Android: Android Studio or a physical device
### Install dependencies
```bash
npm install
```
### Run in development
```bash
# Start the dev server
npm start
# Run on Android
npm run android
# Run on iOS
npm run ios
```
> The app uses a custom native module (`react-native-fast-tflite`), so it requires a development build. It will not run in Expo Go.
### Build with EAS
```bash
# Development APK (Android)
eas build --profile development --platform android
# Preview build (internal distribution)
eas build --profile preview --platform all
# Production build
eas build --profile production --platform all
```
### Model file
The TFLite model (44.8MB) is not included in the repository due to file size.
Download `plant_disease_model.tflite` from the
[v1.0.0 release](https://github.com/Aleksandra1104/Plant-Disease-Detector/releases/tag/v1.0.0)
and place it at `assets/model/plant_disease_model.tflite` before building.
## Permissions
| Permission | Reason |
|---|---|
| Camera | Photograph plant leaves |
| Photo Library | Select existing leaf photos |
## Limitations
**The model works best on a single leaf against a plain, light background.** It was trained
on the PlantVillage dataset, which consists of individual leaves photographed under
controlled lab conditions — one detached leaf, centered, on a white
background with even lighting. The model learned to recognize disease patterns in that
setting, so its accuracy is highest when your photo looks similar.

In practice this means:

- **Cluttered or natural backgrounds reduce accuracy.** A leaf still attached to the plant,
  with soil, other leaves, hands, or sky in the frame, looks very different from the training
  images and can lead to wrong or low-confidence predictions.
- **For best results:** photograph a **single leaf** filling most of the frame, against a
  **plain light surface** (a sheet of paper works well), in **good, even lighting**, with the
  leaf in focus.
- **Lab-to-field gap is real.** Because training used clean studio images, real-world field
  photos are inherently harder for the model. The 30% confidence threshold and entropy
  indicator help surface uncertain cases, but they don't eliminate the gap.
- **Coverage is limited to the 38 PlantVillage classes.** Crops, diseases, or healthy plants
  outside this set won't be recognized correctly. The model will still return its closest
  guess among the classes it knows.

Improving robustness on real-world, in-the-wild photos (varied backgrounds and lighting) is a
known area for future work.
## Disclaimer
Diagnoses are for guidance only. Consult an agricultural expert before making treatment decisions.
