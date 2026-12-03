/**
 * Plant Disease Detector
 *
 * A mobile app that identifies plant diseases from leaf photos.
 * Uses an on-device TFLite model — works completely offline.
 *
 * Flow:
 * 1. User takes a photo or picks from gallery
 * 2. Photo is preprocessed (resize, normalize)
 * 3. TFLite model runs inference on-device
 * 4. Top 3 predictions are shown with confidence scores
 */

import { useState, useEffect } from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Image,
  ScrollView,
  ActivityIndicator,
  SafeAreaView,
  Dimensions,
  Alert,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import * as FileSystem from 'expo-file-system/legacy';
import * as ImageManipulator from 'expo-image-manipulator';
import { Asset } from 'expo-asset';
import { useTensorflowModel } from 'react-native-fast-tflite';
import jpeg from 'jpeg-js';
import { Buffer } from 'buffer';

// ── Constants ─────────────────────────────────────────────────────────────────

const { width: SCREEN_WIDTH } = Dimensions.get('window');

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD  = [0.229, 0.224, 0.225];
const CONFIDENCE_THRESHOLD = 0.3;

// ── Load class names ──────────────────────────────────────────────────────────

const CLASSES = require('./assets/model/classes.json');

function parseClassName(className) {
  const parts = className.split('___');
  if (parts.length === 2) {
    return {
      plant: parts[0].replace(/_/g, ' '),
      disease: parts[1].replace(/_/g, ' '),
      isHealthy: parts[1].toLowerCase() === 'healthy',
    };
  }
  return { plant: className.replace(/_/g, ' '), disease: '', isHealthy: false };
}

// ── Image preprocessing ───────────────────────────────────────────────────────

async function preprocessImage(imageUri) {
  const resized = await ImageManipulator.manipulateAsync(
    imageUri,
    [{ resize: { width: 224, height: 224 } }],
    { format: ImageManipulator.SaveFormat.JPEG, base64: true }
  );

  const rawBytes = Buffer.from(resized.base64, 'base64');
  const { data } = jpeg.decode(rawBytes, { useTArray: true });

  // Channels-first layout [3, 224, 224] — matches PyTorch NCHW format
  const floatArray = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) {
    const r = data[i * 4]     / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    floatArray[i]                 = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    floatArray[224 * 224 + i]     = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    floatArray[224 * 224 * 2 + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }

  return floatArray;
}

function softmax(logits, temperature = 1.0) {
  const scaled = logits.map(l => l / temperature);
  const maxLogit = Math.max(...scaled);
  const exps = scaled.map(x => Math.exp(x - maxLogit));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sumExps);
}

function calcEntropy(probabilities) {
  const entropy = -probabilities.reduce((sum, p) => {
    return sum + (p > 1e-10 ? p * Math.log(p) : 0);
  }, 0);
  const maxEntropy = Math.log(38);
  return entropy / maxEntropy; // normalized 0 to 1
}

function getTopPredictions(probabilities, n = 3) {
  return probabilities
    .map((prob, idx) => ({ prob, idx, ...parseClassName(CLASSES[idx]) }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, n)
    .filter(p => p.prob >= CONFIDENCE_THRESHOLD);
}

// ── Result Card ───────────────────────────────────────────────────────────────

function ResultCard({ prediction, rank }) {
  const isTop = rank === 0;
  const confidencePct = Math.round(prediction.prob * 100);

  return (
    <View style={[styles.resultCard, isTop && styles.resultCardTop]}>
      <View style={styles.resultCardLeft}>
        <Text style={styles.resultEmoji}>
          {prediction.isHealthy ? '✅' : '🍂'}
        </Text>
      </View>
      <View style={styles.resultCardMiddle}>
        <Text style={styles.resultPlant}>{prediction.plant}</Text>
        <Text style={[styles.resultDisease, prediction.isHealthy && styles.resultHealthy]}>
          {prediction.isHealthy ? 'Healthy' : prediction.disease}
        </Text>
        <View style={styles.confidenceBar}>
          <View style={[
            styles.confidenceFill,
            { width: `${confidencePct}%` },
            prediction.isHealthy && styles.confidenceFillHealthy
          ]} />
        </View>
      </View>
      <View style={styles.resultCardRight}>
        <Text style={[styles.confidenceText, isTop && styles.confidenceTextTop]}>
          {confidencePct}%
        </Text>
      </View>
    </View>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [imageUri, setImageUri]       = useState(null);
  const [predictions, setPredictions] = useState(null);
  const [isLoading, setIsLoading]     = useState(false);
  const [error, setError]             = useState(null);
  const [entropy, setEntropy]         = useState(null);
  const [modelLocalUri, setModelLocalUri] = useState(null);

  // In dev builds Metro serves assets over HTTP, which react-native-fast-tflite
  // cannot load. Resolving to a local file:// URI via expo-asset works in both
  // dev and production.
  useEffect(() => {
    Asset.fromModule(require('./assets/model/plant_disease_model.tflite'))
      .downloadAsync()
      .then(a => { if (a.localUri) setModelLocalUri(a.localUri); });
  }, []);

  // const model = useTensorflowModel(
  //   modelLocalUri ?? require('./assets/model/plant_disease_model.tflite'),
  //   []
  // );

  // const modelReady = model.state === 'loaded';
  // const modelError = model.state === 'error';
// Inference Model
const model = useTensorflowModel(
  require('./assets/model/plant_disease_model.tflite'),
  []
);

const modelReady = model.state === 'loaded';
const modelError = model.state === 'error';
  // ── Inference ─────────────────────────────────────────────────────────────

  async function runInference(uri) {
    if (!modelReady) {
      setError('Model is still loading, please wait...');
      return;
    }

    setIsLoading(true);
    setError(null);
    setPredictions(null);

    try {
      const inputTensor = await preprocessImage(uri);
      const outputTensors = await model.model.run([inputTensor]);
      const logits = [...new Float32Array(outputTensors[0])];

      const probabilities = softmax(logits, 2.0); // Higher temperature for softer probabilities

      // Optional: calculate entropy to gauge confidence distribution
      const entropyValue = calcEntropy(probabilities);
      setEntropy(entropyValue);

      const top3 = getTopPredictions(probabilities, 3);

      if (top3.length === 0) {
        setError("Couldn't identify with enough confidence. Try a clearer photo of a single leaf.");
      } else {
        setPredictions(top3);
      }
    } catch (err) {
      console.error('Inference error:', err);
      setError(`Error: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  }

  // ── Camera ────────────────────────────────────────────────────────────────

  async function takePhoto() {
    try {
      const { status } = await ImagePicker.requestCameraPermissionsAsync();
      if (status !== 'granted') {
        Alert.alert('Permission needed', 'Camera access is required to take photos.');
        return;
      }
      const result = await ImagePicker.launchCameraAsync({
        // mediaTypes: ImagePicker.MediaTypeOptions.Images,
         mediaTypes: ['images'],
        quality: 0.8,
        copyToCacheDirectory: true,
      });

      if (!result.canceled && result.assets[0]) {
        const uri = result.assets[0].uri;
        setImageUri(uri);
        await runInference(uri);
      }
    } catch (e) {
      Alert.alert('Camera error', e.message ?? 'Unknown error');
    }
  }

  // ── Gallery ───────────────────────────────────────────────────────────────

  async function pickFromGallery() {
    try {
      const result = await ImagePicker.launchImageLibraryAsync({
        // mediaTypes: ImagePicker.MediaTypeOptions.Images,
         mediaTypes: ['images'],
        quality: 0.8,
        copyToCacheDirectory: true,
      });

      if (!result.canceled && result.assets[0]) {
        const uri = result.assets[0].uri;
        setImageUri(uri);
        await runInference(uri);
      }
    } catch (e) {
      setError(`Gallery error: ${e.message}`);
    }
  }

  // ── Reset ─────────────────────────────────────────────────────────────────

  function reset() {
    setImageUri(null);
    setPredictions(null);
    setError(null);
    setEntropy(null);
  }

  // ── Main view ─────────────────────────────────────────────────────────────

  return (
    <SafeAreaView style={styles.container}>
      <ScrollView contentContainerStyle={styles.scrollContent} showsVerticalScrollIndicator={false}>

        {/* ── Header ── */}
        <View style={styles.header}>
          <Text style={styles.headerEmoji}>🌿</Text>
          <Text style={styles.headerTitle}>Plant Disease{'\n'}Detector</Text>
          <Text style={styles.headerSubtitle}>
            {modelReady ? 'AI model ready — works offline' : 'Loading AI model...'}
          </Text>
          {modelError && (
            <Text style={styles.modelError}>
              Error: {model.error?.message ?? 'Unknown error'}
            </Text>
          )}
        </View>

        {/* ── UPDATED: Image area ──────────────────────────────────────────────
            Before photo chosen:
              Clickable placeholder with camera icon — tapping opens camera.
            After photo chosen:
              Shows the chosen photo. No reset button here. User uses buttons below.
        ── */}
        {imageUri ? (
          <View style={styles.imageContainer}>
            <Image
              source={{ uri: imageUri }}
              style={styles.previewImage}
              onError={(e) => setError(`Image error: ${e.nativeEvent.error}`)}
            />
          </View>
        ) : (
          // UPDATED: placeholder is now a TouchableOpacity that opens the camera
          <TouchableOpacity
            style={styles.placeholder}
            onPress={takePhoto}
            disabled={!modelReady}
            activeOpacity={0.7}
          >
            <Text style={styles.placeholderEmoji}>📷</Text>
            <Text style={styles.placeholderText}>Tap to take a photo{'\n'}of a plant leaf</Text>
          </TouchableOpacity>
        )}

        {/* ── Loading ── */}
        {isLoading && (
          <View style={styles.loadingContainer}>
            <ActivityIndicator size="large" color="#2d7a4f" />
            <Text style={styles.loadingText}>Analyzing leaf...</Text>
          </View>
        )}

        {/* ── Error ── */}
        {error && (
          <View style={styles.errorContainer}>
            <Text style={styles.errorText}>⚠️ {error}</Text>
          </View>
        )}

        {/* ── Results ── */}
        {predictions && predictions.length > 0 && (
          <View style={styles.resultsContainer}>
            <Text style={styles.resultsTitle}>Diagnosis</Text>
            {predictions.map((pred, i) => (
              <ResultCard key={i} prediction={pred} rank={i} />
            ))}
            {/* Entropy display — shows model certainty */}
            <View style={styles.entropyContainer}>
              <Text style={styles.entropyLabel}>Model certainty</Text>
              <View style={styles.entropyBarBg}>
                <View style={[
                  styles.entropyBarFill,
                  { width: `${(1 - entropy) * 100}%` },
                  entropy > 0.5 && styles.entropyBarUncertain
                ]} />
              </View>
              <Text style={styles.entropyValue}>
                {entropy < 0.2 ? 'High' : entropy < 0.4 ? 'Medium' : 'Low'} ({(entropy * 100).toFixed(0)}% entropy)
              </Text>
            </View>
            <Text style={styles.disclaimer}>
              For guidance only. Consult an agricultural expert for treatment decisions.
            </Text>
          </View>
        )}

        {/* ── Tips — only shown before photo is chosen ── */}
        {!imageUri && (
          <View style={styles.tipsContainer}>
            <Text style={styles.tipsTitle}>For best results</Text>
            {[
              '📸  Close-up of a single leaf',
              '🌿  Leaf fills most of the frame',
              '☀️  Good lighting, no harsh shadows',
              '🔍  Diseased area clearly visible',
            ].map((tip, i) => (
              <Text key={i} style={styles.tipText}>{tip}</Text>
            ))}
          </View>
        )}

        {/* ── UPDATED: Buttons ─────────────────────────────────────────────────
            Before photo chosen: only Gallery button (camera = big placeholder above)
            After photo chosen:  both Take New Photo + Gallery buttons
        ── */}
        <View style={styles.buttonsContainer}>
          {imageUri ? (
            <>
              <TouchableOpacity
                style={[styles.btn, styles.btnPrimary, !modelReady && styles.btnDisabled]}
                onPress={takePhoto}
                disabled={!modelReady}
              >
                <Text style={styles.btnPrimaryText}>📷  Take New Photo</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.btn, styles.btnSecondary, !modelReady && styles.btnDisabled]}
                onPress={pickFromGallery}
                disabled={!modelReady}
              >
                <Text style={styles.btnSecondaryText}>🖼  Choose from Gallery</Text>
              </TouchableOpacity>
            </>
          ) : (
            <TouchableOpacity
              style={[styles.btn, styles.btnSecondary, !modelReady && styles.btnDisabled]}
              onPress={pickFromGallery}
              disabled={!modelReady}
            >
              <Text style={styles.btnSecondaryText}>🖼  Choose from Gallery</Text>
            </TouchableOpacity>
          )}
        </View>

      </ScrollView>
    </SafeAreaView>
  );
}

// ── Styles ────────────────────────────────────────────────────────────────────

const styles = StyleSheet.create({
  container:            { flex: 1, backgroundColor: '#f5f7f5' },
  scrollContent:        { paddingBottom: 40 },
  header:               { alignItems: 'center', paddingTop: 32, paddingBottom: 24, paddingHorizontal: 24, backgroundColor: '#1a3a2a' },
  headerEmoji:          { fontSize: 48, marginBottom: 8 },
  headerTitle:          { fontSize: 28, fontWeight: '700', color: '#ffffff', textAlign: 'center', lineHeight: 34, marginBottom: 8 },
  headerSubtitle:       { fontSize: 14, color: '#7fb899', textAlign: 'center' },
  modelError:           { fontSize: 13, color: '#ff6b6b', marginTop: 4 },
  imageContainer:       { margin: 20, borderRadius: 16, overflow: 'hidden', backgroundColor: '#fff', shadowColor: '#000', shadowOffset: { width: 0, height: 2 }, shadowOpacity: 0.1, shadowRadius: 8, elevation: 3 },
  previewImage:         { width: '100%', height: SCREEN_WIDTH - 40 },
  // UPDATED: removed resetBtn and resetBtnText styles — no longer needed
  placeholder:          { margin: 20, height: SCREEN_WIDTH - 40, borderRadius: 16, backgroundColor: '#fff', borderWidth: 2, borderColor: '#e0e8e2', borderStyle: 'dashed', alignItems: 'center', justifyContent: 'center' },
  placeholderEmoji:     { fontSize: 56, marginBottom: 16 },
  placeholderText:      { fontSize: 16, color: '#aaa', textAlign: 'center', lineHeight: 24 },
  loadingContainer:     { alignItems: 'center', paddingVertical: 24 },
  loadingText:          { marginTop: 12, fontSize: 15, color: '#2d7a4f' },
  errorContainer:       { margin: 20, padding: 16, backgroundColor: '#fff3cd', borderRadius: 12, borderLeftWidth: 4, borderLeftColor: '#f0ad4e' },
  errorText:            { fontSize: 14, color: '#856404', lineHeight: 20 },
  resultsContainer:     { margin: 20 },
  resultsTitle:         { fontSize: 20, fontWeight: '700', color: '#1a3a2a', marginBottom: 12 },
  resultCard:           { flexDirection: 'row', alignItems: 'center', backgroundColor: '#fff', borderRadius: 14, padding: 14, marginBottom: 10, shadowColor: '#000', shadowOffset: { width: 0, height: 1 }, shadowOpacity: 0.06, shadowRadius: 4, elevation: 2 },
  resultCardTop:        { borderWidth: 2, borderColor: '#2d7a4f', shadowOpacity: 0.12, shadowRadius: 8, elevation: 4 },
  resultCardLeft:       { width: 40, alignItems: 'center' },
  resultEmoji:          { fontSize: 24 },
  resultCardMiddle:     { flex: 1, paddingHorizontal: 12 },
  resultPlant:          { fontSize: 15, fontWeight: '600', color: '#1a3a2a', marginBottom: 2 },
  resultDisease:        { fontSize: 13, color: '#c0392b', marginBottom: 6 },
  resultHealthy:        { color: '#2d7a4f' },
  confidenceBar:        { height: 4, backgroundColor: '#f0f0f0', borderRadius: 2, overflow: 'hidden' },
  confidenceFill:       { height: '100%', backgroundColor: '#e07b54', borderRadius: 2 },
  confidenceFillHealthy:{ backgroundColor: '#2d7a4f' },
  resultCardRight:      { width: 48, alignItems: 'flex-end' },
  confidenceText:       { fontSize: 15, fontWeight: '600', color: '#888' },
  confidenceTextTop:    { color: '#2d7a4f', fontSize: 17 },
  disclaimer:           { fontSize: 12, color: '#aaa', textAlign: 'center', marginTop: 8, lineHeight: 18 },
  tipsContainer:        { margin: 20, marginTop: 0, padding: 16, backgroundColor: '#fff', borderRadius: 14 },
  tipsTitle:            { fontSize: 15, fontWeight: '600', color: '#1a3a2a', marginBottom: 10 },
  tipText:              { fontSize: 13, color: '#666', lineHeight: 26 },
  buttonsContainer:     { paddingHorizontal: 20, gap: 12 },
  btn:                  { borderRadius: 14, paddingVertical: 16, alignItems: 'center' },
  btnPrimary:           { backgroundColor: '#2d7a4f' },
  btnSecondary:         { backgroundColor: '#fff', borderWidth: 2, borderColor: '#2d7a4f' },
  btnDisabled:          { opacity: 0.5 },
  btnPrimaryText:       { fontSize: 16, fontWeight: '600', color: '#fff' },
  btnSecondaryText:     { fontSize: 16, fontWeight: '600', color: '#2d7a4f' },
  entropyContainer:   { marginTop: 12, marginBottom: 4 },
  entropyLabel:       { fontSize: 12, color: '#888', marginBottom: 4 },
  entropyBarBg:       { height: 6, backgroundColor: '#f0f0f0', borderRadius: 3, overflow: 'hidden', marginBottom: 4 },
  entropyBarFill:     { height: '100%', backgroundColor: '#2d7a4f', borderRadius: 3 },
  entropyBarUncertain:{ backgroundColor: '#e07b54' },
  entropyValue:       { fontSize: 11, color: '#aaa' },
});