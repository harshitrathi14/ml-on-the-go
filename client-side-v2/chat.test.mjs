import test from "node:test";
import assert from "node:assert/strict";
import { parseCSV } from "./data.mjs";
import { detectSchema } from "./schema.mjs";
import { answerLocally, formatChatPrompt } from "./chat.mjs";

test("local questions use actual spreadsheet groups before a prediction is made", () => {
  const data = parseCSV("purchase_id,category,amount\nprivate-1,food,9\nprivate-2,travel,11\nprivate-3,food,8\nprivate-4,travel,3\nprivate-5,other,4");
  data.name = "private-home-file.csv";
  const ctx = { data, detected:detectSchema(data) };
  assert.match(answerLocally("Which category cost the most?",ctx), /food.*largest total.*17/);
  assert.match(answerLocally("Summarize my sheet",ctx), /5 rows/);
  assert.match(answerLocally("Which model should I use?",ctx), /no comparison/);
  const prompt = formatChatPrompt("Which categories stand out?",ctx);
  assert.ok(prompt.includes('"median": 8'));
  assert.doesNotMatch(prompt,/private-home-file|private-1|food|travel/);
  assert.match(formatChatPrompt("How can I start?",{}),/How can I start/);
  assert.throws(() => formatChatPrompt("a".repeat(801),ctx));
});

test("local model questions use the active run's answer and validation measures", () => {
  const report = {active:{target:"late",positiveLabel:"yes",featureImportance:[{feature:"distance",importance:1}],
    algorithm:"logistic",metrics:{test:{auc:.73,psi:.145}}},recommendation:{title:"A narrow lead",explanation:"Logistic led on these records."},
    validationGuidance:{whatHappened:"Two positives were missed.",assessment:"Review later trips.",actions:["Check false alarms."]}};
  assert.match(answerLocally("Which model works best?",{report}),/A narrow lead/);
  assert.match(answerLocally("Which inputs mattered most?",{report}),/distance/);
  assert.match(answerLocally("How many positives did it miss?",{report}),/Two positives/);
  assert.match(answerLocally("What should I do next?",{report}),/Check false alarms/);
  assert.match(answerLocally("What was PSI?",{report}),/test = 0.145/);
});

test("local Ask explains the selected example question with the same computed figures as the portal",async()=>{
  const {descriptiveResult,exampleData}=await import("./examples.mjs");
  for(const [id,question] of [["bakery-waste","Which products have the most unsold units?"],["water-use","Which days had the highest water usage?"],["fuel-use","How much fuel do the routes use?"]]){
    const data=exampleData(id), specific=descriptiveResult(data);
    const answer=answerLocally(question,{data,detected:detectSchema(data)});
    assert.equal(answer,specific.answer+" "+specific.action);
  }
});

test("suggested questions and next steps reflect the open sheet and available model",async()=>{
  const {suggestedQuestions}=await import("./chat.mjs");
  const data=parseCSV("date,revenue_usd\n2025-03-01,93\n2025-03-02,55\n2025-03-02,50");
  const ctx={data,detected:detectSchema(data)};
  const [first]=suggestedQuestions(ctx);
  assert.match(first,/highest sales/);
  assert.match(answerLocally(first,ctx),/105 USD on 2025-03-02/);
  assert.match(answerLocally("What could I try next?",ctx),/orders/);
  assert.ok(!suggestedQuestions(ctx).some(q=>q.includes("method")));
  assert.ok(suggestedQuestions({report:{active:{}}}).some(q=>q.includes("method")));
  assert.ok(!suggestedQuestions({report:{active:{}}}).some(q=>/\bmodel\b/.test(q)));
});

test("practical questions reuse the run's leading supported factor, proposed action and way to check it",()=>{
  const active={algorithm:"logistic",featureImportance:[]};
  const report={active,actionFindings:{items:[
    {feature:"delay_days",label:"Delay days",evidence:"Late jobs had longer delays.",action:"Check the handoff before the next shift.",check:"Track late jobs for a week."},
    {feature:"trip_length",label:"Trip length",evidence:"Second in this run."}
  ]}};
  const answer=answerLocally("What should I do better?",{report});
  assert.match(answer,/Start with Delay days/);assert.match(answer,/Check the handoff/);assert.match(answer,/Track late jobs/);
  assert.match(answerLocally("Which factors mattered most?",{report}),/Delay days, Trip length/);
});

test("local Ask explains deeper spreadsheet patterns and refuses to invent a prediction blind spot",()=>{
  const data=parseCSV("day,usage\n2026-01-01,4\n2026-01-02,9");
  const dataIntelligence={cards:[{id:"change-over-time/day/usage",kind:"change-over-time",headline:"Usage changed later",
    evidence:"The later daily value was higher.",whyItMatters:"The change repeated.",action:"Check what changed.",howToCheck:"Track the next month."}]};
  assert.match(answerLocally("What else stands out?",{data,detected:detectSchema(data),dataIntelligence}),
    /Usage changed later.*Check what changed.*Track the next month/);
  const report={active:{},predictionIntelligence:{cards:[
    {id:"cutoff",title:"Review list trade-off",evidence:"A longer list catches more.",action:"Choose a trial size.",howToCheck:"Count the outcomes."},
    {id:"confidence",title:"How much evidence is there?",evidence:"Thirty rows were kept aside.",action:"Keep a fresh set.",howToCheck:"Count misses."}
  ]}};
  const answer=answerLocally("Where could this check miss cases?",{report});
  assert.match(answer,/did not show a recurring blind spot/);assert.match(answer,/Thirty rows were kept aside/);
});
