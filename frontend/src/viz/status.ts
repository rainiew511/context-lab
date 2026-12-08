/** The engine status line in the header (DESIGN.md section 13). */

import type { StatusMessage } from '../engine/messages';
import { MODELS } from '../engine/models';
import { fileSize } from './format';

export function describeStatus(status: StatusMessage | null): string {
  if (status === null || status.state === 'idle') return 'No model loaded';
  const label = status.model === null ? 'the model' : MODELS[status.model].label;
  switch (status.state) {
    case 'checking-webgpu':
      return 'Checking WebGPU';
    case 'downloading':
      return `Downloading ${label}: ${fileSize(status.receivedBytes ?? 0)} of ${fileSize(status.totalBytes ?? 0)}`;
    case 'loading':
      return `Loading ${label}`;
    case 'ready':
      return `Ready · ${status.backend === 'wasm' ? 'CPU' : 'WebGPU'}${status.message === null ? '' : ` (${status.message})`}`;
    case 'busy':
      return status.queueLength > 0 ? `Busy · ${status.queueLength} waiting` : 'Busy';
    case 'unavailable':
      return status.message ?? `${label} can't run in this browser`;
    case 'failed':
      return `Couldn’t load ${label}`;
  }
}

/** What screen readers hear of the status: each step of loading the model, without the download's progress or each run's busy time. */
export function announceStatus(status: StatusMessage | null): string {
  if (status === null || status.state === 'idle') return '';
  const label = status.model === null ? 'The model' : MODELS[status.model].label;
  switch (status.state) {
    case 'downloading':
      return `Downloading ${label}`;
    case 'ready':
    case 'busy':
      return `${label} is ready`;
    default:
      return describeStatus(status);
  }
}
