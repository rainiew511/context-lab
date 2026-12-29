/** What the page asks the browser: whether it offers WebGPU, whether a model is already downloaded, and the examples' recordings. */

import type { ExampleId } from '../examples/examples';
import { recordingPath, type Recording } from '../examples/recording';
import { CACHE_NAME } from '../engine/modelFiles';
import { MODELS, fileUrl, type ModelKey } from '../engine/models';

export interface PageEnvironment {
  webGpuAvailable(): Promise<boolean>;
  /** True when the model's file is in this browser's Cache Storage, so loading it downloads nothing. */
  modelCached(model: ModelKey): Promise<boolean>;
  /** The example's recording for the model, or null when there is none to show. */
  loadRecording(model: ModelKey, example: ExampleId): Promise<Recording | null>;
}

export const browserEnvironment: PageEnvironment = {
  async webGpuAvailable() {
    try {
      return 'gpu' in navigator && (await navigator.gpu.requestAdapter()) !== null;
    } catch {
      return false;
    }
  },
  async modelCached(model) {
    try {
      return (await caches.match(fileUrl(MODELS[model], MODELS[model].modelFile), { cacheName: CACHE_NAME })) !== undefined;
    } catch {
      return false;
    }
  },
  async loadRecording(model, example) {
    try {
      const response = await fetch(`${import.meta.env.BASE_URL}${recordingPath(model, example)}`);
      return response.ok ? ((await response.json()) as Recording) : null;
    } catch {
      return null;
    }
  },
};
