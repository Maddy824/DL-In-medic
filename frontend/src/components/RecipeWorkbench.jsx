import { useEffect, useState } from 'react';
import { augmentImage } from '../utils/api';
import AugmentationViewer from './AugmentationViewer';

const defaults = {
  version: 1, seed: 42, perspective: true, lighting: true, elastic: true, color: true,
  yaw: 20, pitch: 0, light_angle: 35, deformation: 80, hue: 8, saturation: 1, brightness: 1,
};
const stages = [
  { key: 'perspective', title: 'Viewing angle', fields: [
    ['yaw', 'Yaw (°)', -45, 45, 1], ['pitch', 'Pitch (°)', -45, 45, 1],
  ] },
  { key: 'lighting', title: 'Light direction', fields: [['light_angle', 'Horizontal light angle (°)', -70, 70, 1]] },
  { key: 'elastic', title: 'Deformation', fields: [['deformation', 'Noise amplitude', 0, 160, 1]] },
  { key: 'color', title: 'Colour', fields: [
    ['hue', 'Hue shift (HSV units)', -30, 30, 1], ['saturation', 'Saturation multiplier', 0.5, 1.5, 0.05],
    ['brightness', 'Value multiplier', 0.5, 1.5, 0.05],
  ] },
];

export default function RecipeWorkbench({ file, previewUrl }) {
  const [recipe, setRecipe] = useState(defaults);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(true);
  useEffect(() => {
    if (!file) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const data = await augmentImage(file, recipe, controller.signal);
        if (!controller.signal.aborted) setResult(data);
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message || 'Could not apply recipe');
      } finally {
        if (!controller.signal.aborted) setPending(false);
      }
    }, 180);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [file, recipe]);
  const update = (patch) => {
    setPending(true);
    setError('');
    setRecipe(previous => ({ ...previous, ...patch }));
  };
  if (!file) return <p>Choose the synthetic sample, capture or upload an image in Scan to start the workbench.</p>;
  return (
    <section className="w-full min-w-0 space-y-5 text-white tabular-nums">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold">Augmentation workbench</h2>
          <p className="text-sm text-white/80 mt-1">Recipe v1, fixed deformation seed 42, 256 × 256 pixels</p>
          <p className="text-sm text-white/80">Illustrative image transforms, not measured anatomy or medical assessment. Not clinically validated.</p>
        </div>
        <button className="border border-white/30 rounded-lg px-4 py-2 min-h-11" onClick={() => update(defaults)}>Reset recipe</button>
      </div>
      <div className="grid md:grid-cols-2 gap-5 items-start">
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <figure>{(result?.steps.original || previewUrl) && <img className="w-full aspect-square object-fill rounded-lg" src={result?.steps.original || previewUrl} alt="Original image" />}<figcaption className="mt-2 text-sm">Original</figcaption></figure>
            <figure><div className="aspect-square rounded-lg bg-white/5 overflow-hidden p-2">{result && <img className="w-full h-full object-contain" src={result.steps.augmented} alt="Transformed image" />}</div><figcaption className="mt-2 text-sm">{pending ? 'Updating…' : error ? 'Last successful output' : 'Transformed'}</figcaption></figure>
          </div>
          <p role="status" className="text-sm text-white/80">{pending ? 'Applying current recipe…' : error ? 'Recipe not applied.' : 'Recipe applied. Repeat to reproduce these pixels.'}</p>
          {error && <p role="alert" className="text-red-300">{error}</p>}
        </div>
        <div className="grid gap-3">
          {stages.map(stage => (
            <fieldset key={stage.key} className="glass-card min-w-0 p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <label className="flex items-center gap-2 font-semibold min-h-11"><input className="size-5 accent-medical-400" type="checkbox" checked={recipe[stage.key]} onChange={e => update({ [stage.key]: e.target.checked })} />{stage.title}</label>
                <button className="text-sm underline text-medical-300 min-h-11 shrink-0" aria-label={`Reset ${stage.title}`} onClick={() => update(Object.fromEntries([stage.key, ...stage.fields.map(f => f[0])].map(k => [k, defaults[k]])))}>Reset stage</button>
              </div>
              {stage.fields.map(([key, label, min, max, step]) => (
                <label key={key} className="block text-sm">
                  <span className="flex justify-between gap-2"><span>{label}</span><span className="font-mono">{recipe[key]}</span></span>
                  <input className="w-full min-h-11 accent-medical-400" type="range" min={min} max={max} step={step} value={recipe[key]} disabled={!recipe[stage.key]} onChange={e => update({ [key]: Number(e.target.value) })} />
                </label>
              ))}
            </fieldset>
          ))}
        </div>
      </div>
      {result && <div aria-busy={pending}><p className="text-sm text-white/80 mb-2">{pending || error ? 'Intermediate images from the last successful recipe' : 'Explore the intermediate stages'}</p><AugmentationViewer augData={result} /></div>}
    </section>
  );
}
