import {formatDriverPrompt} from './drivers.mjs';
import {mountPageTools} from './setup-site-tools.mjs';

const MAX_TEXT = 4000;
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const unavailable = 'Open this Site in the ChatGPT desktop app’s built-in browser with Site tools enabled to use your current conversation’s model.';

export function mountReportSiteTools({getSnapshot, presentExplanation}, targetWindow = globalThis.window) {
  const el = id => targetWindow.document.getElementById(id);
  const checkbox = el('report-site-consent'), controls = el('report-site-controls');
  const preview = el('report-site-preview'), status = el('report-site-status');
  let available = false, identity = null, prompt = '', approved = false, revision = null;

  function revoke() {
    approved = false;
    revision = null;
    checkbox.checked = false;
  }
  function refresh() {
    let nextIdentity = null, nextPrompt = '';
    try {
      const snapshot = getSnapshot();
      if (typeof snapshot?.identity === 'string' && snapshot.identity) {
        nextPrompt = formatDriverPrompt(snapshot.summary, snapshot.drivers ?? [], snapshot.outcome, snapshot.recommendation, snapshot.validation);
        nextIdentity = snapshot.identity;
      }
    } catch { /* A partial or invalid report has no shareable summary. */ }
    if (nextIdentity !== identity || nextPrompt !== prompt || !available) revoke();
    identity = nextIdentity;
    prompt = nextPrompt;
    preview.textContent = prompt;
    controls.hidden = !available || !prompt;
    checkbox.disabled = !available || !prompt;
    if (!available) status.textContent = unavailable;
    else if (!prompt) status.textContent = 'Train or score a model to prepare a report.';
    else if (approved) status.textContent = 'Ask your current ChatGPT conversation which model fits your goal, which inputs mattered most or what to check next.';
    else status.textContent = 'Preview the outcome, model comparison, cohort validation metrics and ranked inputs before sharing them with your ChatGPT model.';
  }
  function onConsentChange() {
    const requested = checkbox.checked;
    const displayedIdentity = identity, displayedPrompt = prompt;
    refresh();
    approved = requested && available && Boolean(prompt) && displayedIdentity === identity && displayedPrompt === prompt;
    revision = null;
    checkbox.checked = approved;
    refresh();
  }

  checkbox.addEventListener('change', onConsentChange);
  const remove = mountPageTools({
    onAvailability(value) {
      available = value;
      refresh();
    },
    createTools(assertAvailable) {
      function checkPermission() {
        assertAvailable();
        refresh(); // Guard even when the app has not yet rendered a changed snapshot.
        if (!approved || !prompt) throw new Error('Ask the visitor to allow sharing the current aggregate report first.');
      }
      return [
        {
          name:'read_report_summary',
          description:'Read the visitor-approved outcome, selected label, comparison goal and candidate scores, cohort validation metrics, and up to five ranked predictor names and importance scores. Explain model choice, drivers or next validation steps. The returned revision identifies this read.',
          inputSchema:{type:'object', additionalProperties:false, properties:{}},
          annotations:{readOnlyHint:true, untrustedContentHint:true},
          execute(input = {}) {
            if (!record(input) || Object.keys(input).length) throw new Error('Reading the report takes no arguments.');
            checkPermission();
            revision = crypto.randomUUID();
            return {revision, prompt};
          },
        },
        {
          name:'stage_report_explanation',
          description:'Add your short plain-text explanation of the approved aggregate results to the visitor’s visible report, using the latest revision from read_report_summary.',
          inputSchema:{type:'object', additionalProperties:false, required:['revision','text'],
            properties:{revision:{type:'string',minLength:36,maxLength:36}, text:{type:'string',minLength:1,maxLength:MAX_TEXT}}},
          annotations:{readOnlyHint:false, untrustedContentHint:true},
          execute(input) {
            if (!record(input) || Object.keys(input).length !== 2 || !Object.hasOwn(input,'revision') || !Object.hasOwn(input,'text') ||
                typeof input.revision !== 'string' || typeof input.text !== 'string' || !input.text.trim() ||
                input.text.length > MAX_TEXT || /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(input.text) ||
                /<\/?[a-z][^>]*>/i.test(input.text)) {
              throw new Error('Supply the report revision and up to 4,000 characters of plain-text explanation.');
            }
            checkPermission();
            if (!revision || input.revision !== revision) throw new Error('Read the approved report again before adding an explanation.');
            let added = false;
            try { added = presentExplanation(input.text.trim()) === true; } catch { /* Keep the page's internal errors private. */ }
            if (!added) throw new Error('The report could not accept the explanation. Read the current report again.');
            revision = null;
            status.textContent = 'The explanation from your current ChatGPT conversation is in this report.';
            return {added:true};
          },
        },
      ];
    },
  }, targetWindow);
  refresh();
  return {refresh, dispose() {
    checkbox.removeEventListener('change', onConsentChange);
    remove();
    revoke();
  }};
}
