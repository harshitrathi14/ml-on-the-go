# ML on the Go v2

Open a CSV or Excel workbook (.xlsx) on your phone or laptop, or try a fictional spreadsheet. Read what happened, what you could try, and how to check whether it helped. The on-device intelligence looks for supported changes over time, unusual periods, group differences, concentration and data gaps. A sales sheet can additionally examine seasons, weekdays, discounts, basket size and customer or product mix when those fields are present. If the sheet includes an outcome such as “Paid late?”, the portal can compare prediction methods, show which columns mattered most, find recurring misses and explain review-list trade-offs. Open **My findings** for the results, **Ask a question** for a follow-up, or **Check new entries** to apply the result to another file. Download anything you want to keep before closing the tab.

## What this project is for

Machine learning for people who have never heard the term. Someone who keeps a sheet of bills, sales or visits should be able to use it for daily work without learning any of its vocabulary. Three rules follow, and changes are held to them.

- **Machine learning is the engine.** A prediction comes from methods fitted to the person's own past records and scored on records set aside from fitting. A chatbot reading the same sheet writes an answer; this portal measures one, and the same file and choices give the same numbers. ChatGPT is optional and only ever explains results the engine produced.
- **The person never has to know the vocabulary.** The first screen of every tab uses everyday words, and `plain-language.test.mjs` fails the build when a term such as model, training or threshold appears there. The standard terms and figures stay available under sections marked **For experts**.
- **The defaults do the work.** Messy amounts, dates and answers are tidied, the event is suggested, three methods are compared and one is recommended. Every result says how many real events it caught and missed, whether that beats picking at random, and how it was worked out.

## Run the personal edition

Install Node.js 22.12 or newer, then run these commands in this folder.

```sh
npm ci
npm start
```

Open the printed loopback address. The default is **http://127.0.0.1:5173/**. Set the environment variable `PORT` to choose a different port. **Try sample data** and **Try sample batch** exercise the workflow with fictitious customer churn records. Installation downloads the dependencies. Selecting a CSV, training, scoring, monitoring, and exporting results work without an internet connection when the personal server is running and the dependencies are installed.

## Start with a spreadsheet

Open **How to use it** for a walkthrough. The example picker includes eleven fictional business and household spreadsheets. Each one explains what to record, a question it can answer, and how to use the result. Opening an example does not train a model or consume an analysis.

Use files up to 32 MiB. For Excel files with multiple sheets, select the sheet to explore. Save older .xls workbooks as .xlsx or CSV. The training cohort supports up to 50,000 rows, with additional limits on encoded data and device memory.

The portal reads sheets the way people keep them. Amounts such as `₹1,200`, `Rs. 500`, `(300)` or `45%` become numbers, placeholders such as `N/A` in a number column become blanks, and dates such as `15/03/2025`, `15 Mar 2025` or `March 15, 2025` become ISO dates. A date like `03/04/2025` is read day first unless the column proves otherwise, and one button switches an undecided column to month first. Answers typed in different ways, such as `Yes`, `yes` and `YES`, are merged. **We tidied N columns** lists every change. The predictions CSV contains the tidied values.

A sheet without a yes/no column can still be used. Open **My sheet has no yes/no column**. For a column of numbers, such as days to pay, choose the level that counts as the event (the middle value is suggested) and the portal adds a yes/no column for entries above it. A column with three to twelve answers, such as Paid, Late and Unpaid, works the same way: choose the answer to look for, and the portal adds a yes/no column for it and leaves the original column out of the inputs.

Download the training template in **My spreadsheet** for a complete synthetic example. Use one header row with unique column names, one observation per subsequent row and one column containing the observed outcome. For example, each row might represent a customer account at month end, and the outcome might record whether that account closed within the next 30 days. Include both observed outcomes in the training data.

When the sheet clearly records an event such as a purchase, the portal shows the outcome column and the answer it will look for. Select **Look for warning signs** to compare three methods on your device. If the outcome is unclear, choose the column that records what actually happened and which answer interests you. You can always use **Change the event**. Under **Review the event details or ask your own AI**, you can edit the definition and add a time window if you know it. The portal leaves the timing blank when the sheet does not establish it. Use the optional input settings to keep only information you would have known before the event. For example, a cancellation date would reveal whether an account closed. Collection of dates and amounts alone still gives you descriptive highlights without a prediction check.

The initial suggestions run on your device. To have your own signed-in ChatGPT draft the setup, open the Site in the ChatGPT desktop app’s built-in browser using a supported model with Site tools enabled. Open a CSV, review the setup information and allow sharing for this dataset. Ask ChatGPT, “Suggest my prediction setup.” The assistant can read the setup information and put its draft into the portal for you to review. A new file or outcome selection resets sharing. You control which suggestions reach the training form. [OpenAI Site tools guide](https://learn.chatgpt.com/docs/webmcp)

The only dataset information provided through the setup tools is column names and types, the selected outcome, its two observed labels, and the label you want to predict. These tools cannot read CSV records, filenames or text you entered in the form. Drafting fields does not use the hosted workbench's free analysis. On mobile and in ordinary browsers, starting a Site session gives the portal visitor identity. Automatic in-page requests against that visitor’s ChatGPT plan require OpenAI approval and the visitor’s permission. [OpenAI plan usage guide](https://developers.openai.com/siwc/token-sharing-open-source)

If you have configured a separate provider, open **Get suggestions with my own AI model** to preview the prompt and request a draft. With your own API key the browser calls the chosen provider and that provider bills your account. The personal edition also supports direct setup requests through an eligible connected ChatGPT plan.

A prediction check shows which step it is on and can be stopped; a stopped check does not count as an analysis. In **Check new entries**, each flagged entry lists its main reasons: the inputs that raise its estimate most compared with a typical past entry. Reasons cover the highest estimates first, within a budget of about 30,000 input comparisons per file, and are added to the predictions CSV as `main_reasons`. They describe the fitted pattern, not a cause. A slider sets how many entries to review and shows what that cutoff caught and missed, using known answers in the new file or, without them, the past entries held back for testing.

Tick **Keep this result on this device** in **My findings** to store the spreadsheet, the fitted methods and their results in this browser's IndexedDB so the result can be reopened after the tab closes. Nothing is uploaded. Untick it, or use **Delete the saved copy**, to remove it. Without it, the browser asks before a tab with an unsaved result is closed.

For a new batch, select the active model in **Check new entries** and download its scoring template. It contains the input headers for that model. Fill one row per prediction. The outcome label is optional for scoring and enables labeled evaluation when available.

The built-in summary and local HTML and JSON reports retain the prediction definition. A native workbench model package retains it when exported and imported. Older model packages can be scored without this metadata. Review the definition and labels when sharing a model or report.

## What runs on the device

- Descriptive intelligence checks a deterministic, spread-out sample of up to 8,192 rows and uses full-column counts for missing values and units. It withholds group and numeric comparisons unless the direction repeats in two independent portions of the file. Personal identifiers, sensitive traits, likely outcome leaks, exact copies and simple arithmetic duplicates are excluded. Findings are observational: they suggest questions to test, not causes.
- After a prediction run, a second intelligence layer uses only eligible held-out rows. It checks where actual events were missed more often, whether predicted chance ranges matched observed outcomes, how performance compared across holdouts and what alternative cutoffs would do to catches, false alarms and review workload. Sparse evidence produces a collection task instead of a confident comparison.
- The browser reads the selected files into memory. All three built-in algorithms fit preprocessing on the training cohort. The same fitted transformations score subsequent batches. Python runs locally in a WebAssembly worker using the bundled Pyodide runtime. Python fits preprocessing and trains and scores the three built-in models: logistic regression, random forest and gradient boosting. Spreadsheet parsing, cohort evaluation and the interface run in JavaScript. Imported ONNX models use ONNX Runtime Web.
- Select a binary outcome, a positive label, input features and a seed. Random splits are stratified. For time-ordered cohorts, select a column with ISO dates or timestamps. The workbench keeps tied timestamps together. Two additional holdouts assess stability. Small or single-class cohorts can have undefined metrics.
- The model comparison uses the same held-out rows for every model trained in a run. By default it recommends the model that best ranks positives ahead of negatives (ROC AUC). You can instead compare how many actual positives it catches (recall), how often its positive predictions are right (precision), or how well it balances the two (F1). The recommendation gives the scores behind its choice and flags ties or missing evidence. Changing the comparison goal lets you review the trade-off without retraining. Changing the scoring threshold affects batch decisions. Comparisons of precision, recall and F1 use the original evaluation threshold.
- The validation tables show class counts, confusion counts, accuracy, precision, recall, F1, ROC AUC, KS, Gini, Brier score and log loss for each split. Score PSI and input CSI use the training distribution as their reference. A chronological split has an out-of-time cohort; a seeded random split has two random holdouts. The next steps use the measured results, including missed positives, false alerts, and changes in ranking or distributions.
- In **My findings**, open **Inspect or download the split datasets** to review training, test or holdout rows from the completed run. Choose all rows, missed positives or false alarms. Each download contains the original columns plus the active model’s probability and predicted label at its evaluation threshold. Row-level data stays in the tab and its local CSV downloads.
- Native JSON packages include fitted preprocessing, category vocabulary, predictor names and learned parameters. Treat them as user-owned artifacts. Import a previously exported package or bring a compatible ONNX probability classifier. For ONNX, specify the numeric input order and index of the positive class. The file must include all model weights and accept the tensor format shown in the importer.
- A reference batch lets the browser calculate score drift (PSI) and feature drift (CSI). Training supplies a default reference for models fitted in the current tab. For an imported model, select a reference CSV on your device.
- HTML, JSON and print-to-PDF session reports are generated locally. The predictions CSV includes the original records plus prediction fields. Closing the tab ends the data session unless you chose to keep the result on this device. The hosted Site provides access to the app through the Site audience settings.

## Ask questions and get explanations

In **Ask a question**, type a question about the current sheet or choose a suggested question. On-device answers can summarize a column, explain a supported pattern, identify where a prediction check needs attention or turn a finding into a practical next step. For a more open-ended conversation, review the exact question and summary before sending them to your configured provider or allowing your current ChatGPT desktop conversation to answer. The portal labels each answer with its source.

The built-in summary works offline. Using **Generate explanation** with a configured provider sends the prompt in **Preview explanation data**. It contains a fixed instruction, the algorithm identifier, and available numeric metrics. The prediction definition, target labels, source records, column names, filenames, category values and model weights stay out of this provider prompt.

**What mattered most?** shows the leading recorded factor, an example comparison when enough past entries are available, a practical step to try and a way to measure the result. Expand the additional factors, reliability checks or method comparison for full figures and their plain-language meanings. For example, a loan dataset might contain a default outcome, while a sales dataset might record a purchase. Each chart uses the fitted model’s own ranking for its selected outcome. Imported ONNX models do not provide this ranking.

In the ChatGPT desktop app’s built-in browser, open **My findings** after running a model. Preview the metrics, selected outcome and label, up to five ranked inputs, and the available model comparison for your goal. Allow your current ChatGPT conversation to read that preview, then ask “Which model should I choose and why?” or “Which inputs mattered most for my outcome?” Its explanation appears alongside the metrics and is included in report exports. Two further Site tools follow the same preview-and-consent pattern. **Explain one flagged entry with my ChatGPT** shares one chosen entry's model inputs, its estimate and its main reasons, with names, IDs and contact details withheld; this is the only tool that shares values from a row. **Write a summary for my team with my ChatGPT** shares counts and up to three column names and returns a short draft to copy. Changing the comparison goal, active model or scoring batch updates the preview and resets sharing. The model that you trained or imported on your device produces the predictions.

- **Bring your own key.** Select OpenAI, Anthropic or Gemini and enter your provider's model ID and key for this tab. The browser sends the request directly to the chosen provider. Your account pays for that provider's inference. The workbench does not persist API keys.
- **Run a local language model.** Start Ollama or LM Studio on your own device, load a local model, and enter its model ID. Your server must allow requests from the app's exact origin. The browser may prompt for local-network access. A provider connection error leaves the built-in summary available.
- **Use a ChatGPT plan.** In the loopback personal edition, select ChatGPT, use **Continue with ChatGPT**, and grant plan usage. Choose a model from the account's catalog. The local process stores the sign-in credentials in an owner-only directory under `~/.config/ml-on-the-go/plan-v2` and uses the public Responses API with storage disabled. **Manage usage** opens ChatGPT settings. Eligible accounts and approved integrations can use this billing route. A hosted Site login grants access to the Site. Enabling subscription inference for a remotely hosted application requires OpenAI approval. [OpenAI integration guide](https://developers.openai.com/siwc/quickstart)

## Free and paid access

The hosted workbench gives each signed-in Site account one completed analysis. A training run can compare multiple models. For a model brought into the workbench, its first successful scoring run counts as the analysis. The account can review results, export reports and score follow-up batches with those models in the same session. Changing settings or a failed run preserves the free allowance. Leaving a tab mid-run releases the pending reservation after 30 minutes.

The hosted server stores a pseudonymous account identifier, run reservation and completion state, and any subscription entitlement. The browser sends only an opaque run identifier when metering training or scoring. Account-level metering governs the hosted service. The downloadable personal edition runs independently and is unmetered.

The private pilot supports an explicitly labeled simulated checkout for the configured test owner. Live billing requires an operator-configured Razorpay merchant account and subscription plan. The customer sees the merchant's plan terms before opening hosted checkout. The payment provider collects payment details. Before offering ChatGPT subscription inference as a paid or hosted feature, obtain the necessary OpenAI approval.

## Build and verify the repository edition

```sh
node --test *.test.mjs
python3 build.py
```

The repository build packages the branded interface, the same-origin ONNX Runtime Web assets, and the personal-edition source download into a Sites Worker. The Worker uses a D1 binding named `DB` and the SQL migrations under `drizzle/`. Sites supplies the authenticated account headers. The application relies on the hosting platform to authenticate those headers before forwarding a request.

The private pilot sets `ACCESS_TEST_MODE=owner-private` and a server-side `ACCESS_TEST_OWNER_EMAIL`. For commercial billing, configure `ACCESS_BILLING_MODE=razorpay`, `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, `RAZORPAY_PLAN_ID` and `RAZORPAY_TOTAL_COUNT` in the host's runtime settings. Price and cadence come from the configured provider plan. Switch billing on only for the intended audience. The personal edition downloaded from the Site includes the loopback app and its tests. To check Python artifact compatibility with the original JavaScript implementation, run `python3 -m unittest test_browser_pipeline` in that folder.
