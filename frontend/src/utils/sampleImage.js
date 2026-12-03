import { blobFromDataUrl } from './api';

// A synthetic geometric pattern (not a medical image). Embedded so it works offline.
import SAMPLE from './samplePattern.json';

export function makeSampleImage() {
  return new File([blobFromDataUrl(SAMPLE)], 'sample-pattern.png', { type: 'image/png' });
}
