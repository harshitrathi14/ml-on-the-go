// One ROC vertex per distinct test score. Every case tied at a cutoff changes class together.
export function testCurve(entry) {
  const model=entry?.model, source=entry?.cohortSource, indices=source?.indices?.test, scores=entry?.cohortScores?.test;
  if (!model || !source?.data?.rows || !indices || !scores || indices.length!==scores.length) return null;
  const bins=new Map(), seen=new Set();
  let positives=0, negatives=0;
  for(let i=0;i<indices.length;i++) {
    const index=indices[i], row=source.data.rows[index], value=scores[i];
    if (!Number.isInteger(index) || !row || seen.has(index) || !Number.isFinite(value) || value<0 || value>1) continue;
    const label=String(row[model.target]??"").trim();
    if (!label || (label!==model.positiveLabel && label!==model.negativeLabel)) continue;
    seen.add(index);
    const group=bins.get(value) || {score:value,positive:0,negative:0};
    if (label===model.positiveLabel) {group.positive++;positives++;} else {group.negative++;negatives++;}
    bins.set(value,group);
  }
  let found=0, flagged=0, area=0;
  const groups=[...bins.values()].sort((a,b)=>b.score-a.score).map(group=>{
    const previous=found;
    found+=group.positive; flagged+=group.negative;
    area+=group.negative*(previous+found)/2;
    return {score:group.score,tp:found,fp:flagged};
  });
  return {groups,positives,negatives,skipped:indices.length-positives-negatives,auc:positives && negatives ? area/(positives*negatives) : null};
}

export function testCounts(curve, cutoff) {
  let low=0,high=curve.groups.length;
  while(low<high) {
    const mid=Math.floor((low+high)/2);
    if (curve.groups[mid].score>=cutoff) low=mid+1;
    else high=mid;
  }
  const tp=curve.groups[low-1]?.tp??0, fp=curve.groups[low-1]?.fp??0;
  return {tp,fp,fn:curve.positives-tp,tn:curve.negatives-fp};
}

function rocChart(doc,curve) {
  const element=(tag,attributes,text) => {
    const el=doc.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [name,value] of Object.entries(attributes)) el.setAttribute(name,String(value));
    if (text) el.textContent=text;
    return el;
  };
  const svg=element("svg",{viewBox:"0 0 370 170",role:"img","aria-label":"Held-out ROC curve. Moving right increases the share of negatives flagged, and moving up increases the share of positives found."});
  svg.style.cssText="width:100%;max-width:30rem;height:auto;display:block";
  const left=46,right=353,top=14,bottom=136;
  const x=fp=>left+(right-left)*fp/curve.negatives, y=tp=>bottom-(bottom-top)*tp/curve.positives;
  for(const fraction of [0,.5,1]) {
    const atX=left+(right-left)*fraction,atY=bottom-(bottom-top)*fraction, label=(100*fraction)+"%";
    svg.append(element("line",{x1:left,x2:right,y1:atY,y2:atY,stroke:"#d3ddd6"}),
      element("text",{x:left-4,y:atY+4,"text-anchor":"end","font-size":"12",fill:"currentColor"},label),
      element("text",{x:atX,y:bottom+16,"text-anchor":"middle","font-size":"12",fill:"currentColor"},label));
  }
  svg.append(element("line",{x1:left,x2:right,y1:bottom,y2:top,stroke:"#7e8e86","stroke-dasharray":"4 4"}),
    element("polyline",{points:[left+","+bottom,...curve.groups.map(g=>x(g.fp).toFixed(2)+","+y(g.tp).toFixed(2))].join(" "),
      fill:"none",stroke:"#245a4c","stroke-width":"2.5","stroke-linejoin":"round"}));
  const marker=element("circle",{r:"4.5",fill:"#172e26",stroke:"white","stroke-width":"1.4"});
  svg.append(marker);
  return {svg, move({tp,fp}) {marker.setAttribute("cx",x(fp));marker.setAttribute("cy",y(tp));}};
}

export function mountTestRoc(container) {
  const doc=container.ownerDocument, panel=container.closest("details");
  let current,rendered;
  function render() {
    if ((panel && !panel.open) || rendered===current) return;
    rendered=current; container.replaceChildren();
    if(!current?.cohortScores?.test) {container.hidden=true;return;}
    const curve=testCurve(current);
    container.hidden=!curve; if(!curve) return;
    const heading=doc.createElement("h4"), summary=doc.createElement("p");
    heading.textContent="How does the score cutoff affect test results?"; container.append(heading,summary);
    const total=curve.positives+curve.negatives;
    if (!total) {summary.textContent="There are no test rows with a usable score and observed outcome.";return;}
    let chart;
    if (curve.auc===null) summary.textContent="The test contains only one recorded outcome. The counts below are available, but a ROC curve needs both outcomes.";
    else {
      summary.textContent="Test ROC AUC was "+curve.auc.toFixed(3)+". The curve shows the share of real events found (up) against the share of other cases incorrectly flagged (right). The dotted line shows chance ranking.";
      chart=rocChart(doc,curve);container.append(chart.svg);
    }
    const label=doc.createElement("label"), slider=doc.createElement("input"), caption=doc.createElement("span");
    label.className="field";label.append(caption,slider);slider.type="range";slider.min="0";slider.max="1";slider.step="any";
    slider.value=String(Number.isFinite(current.model.threshold)?current.model.threshold:.5);
    const result=doc.createElement("p"), help=doc.createElement("p");
    result.setAttribute("role","status");help.className="hint";
    help.textContent="This preview changes only the test counts shown here. Scores equal to the cutoff count as flagged." +
      (curve.skipped ? " Skipped "+curve.skipped+" rows with missing or unusable data." : "");
    container.append(label,result,help);
    function update() {
      const cutoff=Number(slider.valueAsNumber.toFixed(4)), n=testCounts(curve,cutoff);
      const shown=String(cutoff);slider.value=shown;
      caption.textContent="Preview cutoff · "+shown;
      slider.setAttribute("aria-label","Preview test score cutoff");slider.setAttribute("aria-valuetext",shown);
      result.textContent="Found "+n.tp+" of "+curve.positives+" real events and missed "+n.fn+". It raised "+n.fp+" false alarms among "+curve.negatives+" other cases.";
      chart?.move(n);
    }
    slider.addEventListener("input",update);
    slider.addEventListener("keydown",event=>{
      const step=event.shiftKey ? 0.1 : 0.01;
      const changes={ArrowLeft:-step,ArrowDown:-step,ArrowRight:step,ArrowUp:step};
      if (!Object.hasOwn(changes,event.key)) return;
      event.preventDefault();slider.value=String(Math.max(0,Math.min(1,slider.valueAsNumber+changes[event.key])));update();
    });
    update();
  }
  panel?.addEventListener("toggle",render);
  return {setModel(entry) {
    if(current!==entry){current=entry;container.replaceChildren();container.hidden=true;rendered=undefined;}
    render();
  }};
}
