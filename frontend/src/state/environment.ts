/** What the page asks the browser before loading a model: whether it offers WebGPU. */

export interface PageEnvironment {
  webGpuAvailable(): Promise<boolean>;
}

export const browserEnvironment: PageEnvironment = {
  async webGpuAvailable() {
    try {
      return 'gpu' in navigator && (await navigator.gpu.requestAdapter()) !== null;
    } catch {
      return false;
    }
  },
};
