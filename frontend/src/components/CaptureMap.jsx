import { useEffect, useState } from 'react';
import { getCaptureMap } from '../utils/api';

const metrics = { mean_gray: 'Mean grayscale intensity', gray_std: 'Grayscale standard deviation' };

export default function CaptureMap() {
  const [map, setMap] = useState(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [metric, setMetric] = useState('mean_gray');
  const [selected, setSelected] = useState(12);
  useEffect(() => {
    const controller = new AbortController();
    getCaptureMap(controller.signal).then(data => {
      if (!controller.signal.aborted) setMap(data);
    }).catch(err => {
      if (!controller.signal.aborted) setError(err.message);
    });
    return () => controller.abort();
  }, [attempt]);
  const choices = { ...metrics };
  if (map?.model_loaded) {
    for (const item of map.cells[0].classifier.all_predictions) {
      choices[`score:${item.class}`] = `Checkpoint score: ${item.class}`;
    }
  }
  const isScore = metric.startsWith('score:');
  const values = map?.cells.map(c => isScore
    ? c.classifier.all_predictions.find(item => item.class === metric.slice(6)).probability
    : c.measurements[metric]) || [];
  const precision = isScore ? 3 : 1;
  const detailPrecision = isScore ? 4 : 2;
  const low = Math.min(...values), high = Math.max(...values);
  const cell = map?.cells[selected];
  return (
    <section className="w-full min-w-0 text-white space-y-5 tabular-nums">
      <div>
        <h2 className="text-2xl font-bold">Capture conditions map</h2>
        <p className="text-sm text-white/80 mt-1">One fictional geometric pattern. 25 combinations of viewing angle and light direction. Deformation and colour are disabled.</p>
        <p className="text-sm text-white/80">Educational image measurements only. Not a medical device or clinically validated; no diagnosis or medical risk estimates.</p>
      </div>
      {!map && (error ? <div role="alert">{error} <button className="underline min-h-11" onClick={() => { setError(''); setAttempt(a => a + 1); }}>Retry</button></div> : <p role="status">Computing synthetic capture map…</p>)}
      {map && (
        <div className="grid lg:grid-cols-2 gap-6 items-start">
          <div className="glass-card min-w-0 p-3 sm:p-4 space-y-3">
            <label className="block text-sm">Colour cells by measurement <select className="block mt-1 text-white bg-gray-900 border border-white/30 rounded p-2 w-full min-h-11" value={metric} onChange={e => setMetric(e.target.value)}>{Object.entries(choices).map(([key, title]) => <option key={key} value={key}>{title}</option>)}</select></label>
            <p className="text-sm text-center">Viewing yaw (°)</p>
            <table className="w-full table-fixed text-center text-xs sm:text-sm border-separate border-spacing-0.5">
              <caption className="sr-only">Capture map by light angle and viewing yaw</caption>
              <thead><tr><th scope="col" className="w-11">Light °</th>{map.yaw_angles.map(angle => <th scope="col" key={angle}>{angle}</th>)}</tr></thead>
              <tbody>{map.light_angles.map((angle, row) => <tr key={angle}><th scope="row">{angle}</th>{map.yaw_angles.map((yaw, col) => {
                const i = row * map.yaw_angles.length + col;
                const value = values[i];
                const shade = Math.round(28 + (high === low ? 0.5 : (value-low)/(high-low)) * 50);
                return <td key={yaw}><button aria-label={`Yaw ${yaw}°, light ${angle}°, ${choices[metric]} ${value.toFixed(detailPrecision)}`} aria-pressed={selected === i} onClick={() => setSelected(i)} className={`w-full min-h-12 text-xs sm:text-sm tabular-nums rounded border-2 py-2 ${selected === i ? 'border-white' : 'border-transparent'}`} style={{ background: `hsl(174 55% ${shade}%)`, color: shade > 32 ? '#000' : '#fff' }}>{value.toFixed(precision)}</button></td>;
              })}</tr>)}</tbody>
            </table>
            <div className="h-2 rounded" style={{ background: 'linear-gradient(90deg,hsl(174 55% 28%),hsl(174 55% 78%))' }} />
            <div className="flex justify-between text-sm"><span>{low.toFixed(detailPrecision)} low</span><span>{high.toFixed(detailPrecision)} high</span></div>
            <p className="text-sm text-white/80">{isScore ? 'Uncalibrated checkpoint softmax score (0–1) on a fictional, out-of-domain pattern. Not a disease probability.' : 'Both measurements use 8-bit grayscale (0–255): mean = average pixel intensity; standard deviation = spread of pixel intensities.'} Colour scale uses the observed range.</p>
          </div>
          <div className="glass-card min-w-0 p-3 sm:p-4 space-y-4">
            <h3 className="font-semibold">Yaw {cell.recipe.yaw}°, light {cell.recipe.light_angle}°</h3>
            <div className="grid grid-cols-2 gap-3">
              <figure><img src={map.original} alt="Original fictional geometric pattern" className="w-full rounded-lg" /><figcaption className="text-sm mt-1">Original</figcaption></figure>
              <figure><img src={cell.image} alt="Selected transformed pattern" className="w-full rounded-lg" /><figcaption className="text-sm mt-1">Selected capture</figcaption></figure>
            </div>
            <dl className="space-y-2 text-sm">{Object.entries(metrics).map(([key, title]) => <div key={key} className="flex flex-wrap justify-between gap-2"><dt>{title}</dt><dd className="font-mono">{map.original_measurements[key].toFixed(2)} to {cell.measurements[key].toFixed(2)}</dd></div>)}</dl>
            {map.model_loaded ? <div className="border-t border-white/20 pt-3 text-sm space-y-2"><h4 className="font-semibold">Experimental checkpoint scores</h4><p className="text-white/80">Out-of-domain fictional input. Softmax scores, not disease probabilities or diagnoses.</p>{cell.classifier.all_predictions.map(item => <div key={item.class} className="flex justify-between gap-2"><span>{item.class}</span><span className="font-mono">{item.probability.toFixed(4)}</span></div>)}</div> : <p className="text-sm text-white/80">No trained checkpoint loaded. No classifier output.</p>}
          </div>
        </div>
      )}
    </section>
  );
}
