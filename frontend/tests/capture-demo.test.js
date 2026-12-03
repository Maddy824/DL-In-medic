import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { Window } from 'happy-dom';

const html = readFileSync(new URL('../demo/capture-map.html', import.meta.url), 'utf8');

test('standalone demo is interactive with all network APIs denied', async () => {
  const requests = [];
  function deny(...args) { requests.push(args); throw new Error('Unexpected network access'); }
  const browser = new Window({ url: 'file:///capture-map.html', settings: {
    disableJavaScriptEvaluation: true,
    fetch: { interceptor: { beforeAsyncRequest: deny, beforeSyncRequest: deny } },
  } });
  try {
    const { document } = browser;
    document.write(html);
    const policy = document.querySelector('meta[http-equiv="Content-Security-Policy"]').content;
    assert.match(policy, /default-src 'none'/);
    assert.match(policy, /connect-src 'none'/);
    assert.match(policy, /img-src data:/);
    assert.ok(!document.querySelector('script[src],link[href],iframe,object,embed,form,base'));
    for (const image of document.querySelectorAll('img')) assert.match(image.getAttribute('src'), /^data:image\/png;base64,/);
    const scripts = [...document.querySelectorAll('script:not([type])')];
    assert.equal(scripts.length, 1);
    runInNewContext(scripts[0].textContent, {
      document, fetch: deny, XMLHttpRequest: deny, WebSocket: deny, EventSource: deny,
      navigator: { sendBeacon: deny },
    });
    const data = JSON.parse(document.getElementById('capture-data').textContent);
    const buttons = [...document.querySelectorAll('td button')];
    function checkLegend(metric) {
      const values = data.cells.map(cell => cell.measurements[metric]);
      assert.equal(document.getElementById('low').textContent, `Low: ${Math.min(...values).toFixed(2)}`);
      assert.equal(document.getElementById('high').textContent, `High: ${Math.max(...values).toFixed(2)}`);
    }
    assert.equal(buttons.length, 25);
    assert.equal(buttons[12].getAttribute('aria-pressed'), 'true');
    checkLegend('mean_gray');
    for (let i = 0; i < buttons.length; i++) {
      buttons[i].click();
      assert.equal(buttons[i].getAttribute('aria-pressed'), 'true');
      assert.equal(document.getElementById('transformed').getAttribute('src'), data.cells[i].image);
      assert.match(document.getElementById('mean').textContent, new RegExp(data.cells[i].measurements.mean_gray.toFixed(2) + '$'));
    }
    const select = document.getElementById('metric');
    select.value = 'gray_std';
    select.dispatchEvent(new browser.Event('change'));
    checkLegend('gray_std');
    assert.equal(buttons[0].textContent, data.cells[0].measurements.gray_std.toFixed(1));
    assert.equal(buttons[24].getAttribute('aria-pressed'), 'true');
    buttons[24].dispatchEvent(new browser.KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
    assert.equal(buttons[19].getAttribute('aria-pressed'), 'true');
    assert.equal(document.activeElement, buttons[19]);
    for (const image of document.querySelectorAll('img')) assert.match(image.getAttribute('src'), /^data:image\/png;base64,/);
    assert.deepEqual(requests, []);
  } finally { await browser.close(); }
});
