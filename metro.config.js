
const { getDefaultConfig } = require('expo/metro-config');
const config = getDefaultConfig(__dirname);
config.resolver.assetExts.push('tflite'); // Tell Metro bundler to include .tflite files as assets
module.exports = config;