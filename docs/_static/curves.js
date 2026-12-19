// Monthly zero rates sampled at build time, in percentage points.
const svg = document.querySelector("#plot");
const series = JSON.parse(document.querySelector(".panel").dataset.series);
const forwards = JSON.parse(document.querySelector(".panel").dataset.fx);
const slider = document.querySelector("#months");
const quotes = [...document.querySelectorAll(".quotes div")];
const colors = quotes.map(el => getComputedStyle(el).getPropertyValue("--color"));
const low = Math.floor(Math.min(...series.flat()) * 2) / 2;
const high = Math.ceil(Math.max(...series.flat()) * 2) / 2;
const left = 42;
let width, height, cursor, dots;
const x = month => left + (month - 1) * width / 119;
const y = rate => 10 + (high - rate) * height / (high - low);

function draw(tag, attributes, text = "") {
  const element = document.createElementNS(svg.namespaceURI, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  element.textContent = text;
  svg.appendChild(element);
  return element;
}

function selectMonth() {
  const month = Number(slider.value);
  const label = month % 12 ? month + "M" : (month / 12) + "Y";
  document.querySelector("#term").value = label;
  slider.setAttribute("aria-valuetext", month + " months");
  const forward = forwards[month - 1];
  document.querySelector("#n").textContent = month;
  document.querySelector("#fx").value = forward.toFixed(4) + " CLP/USD";
  document.querySelector("#amount").value = "CLP " + (100000 * forward).toLocaleString(
    "en-US", { maximumFractionDigits: 0 }
  );
  cursor.setAttribute("x1", x(month));
  cursor.setAttribute("x2", x(month));
  series.forEach((rates, i) => {
    const rate = rates[month - 1];
    quotes[i].querySelector("output").value = rate.toFixed(3) + "%";
    dots[i].setAttribute("cx", x(month));
    dots[i].setAttribute("cy", y(rate));
  });
}

function render() {
  svg.replaceChildren();
  width = svg.clientWidth - left - 14;
  height = svg.clientHeight - 34;
  for (let rate = low; rate <= high; rate += 0.5) {
    draw("line", { x1: left, y1: y(rate), x2: x(120), y2: y(rate), stroke: "#ffffff27" });
    draw("text", { x: 0, y: y(rate) + 4 }, rate.toFixed(1) + "%");
  }
  for (const year of [1, 3, 5, 7, 10]) {
    draw("text", { x: x(year * 12), y: height + 31, "text-anchor": "middle" }, year + "Y");
  }
  series.forEach((rates, i) => {
    const points = rates.map((r, j) => x(j + 1) + "," + y(r)).join(" ");
    draw("polyline", { points, fill: "none", stroke: colors[i], "stroke-width": 2.4,
      "stroke-linejoin": "round", "stroke-dasharray": i === 2 ? "5 4" : "none" });
  });
  cursor = draw("line", { y1: 8, y2: height + 10, stroke: "#ffffffab", "stroke-dasharray": "3 4" });
  dots = colors.map(fill => draw("circle", { r: 4.5, fill, stroke: "#123536", "stroke-width": 1.5 }));
  selectMonth();
}

function point(event) {
  slider.value = 1 + Math.round((event.clientX - svg.getBoundingClientRect().left - left) * 119 / width);
  selectMonth();
}
slider.addEventListener("input", selectMonth);
svg.addEventListener("pointermove", point);
svg.addEventListener("pointerdown", point);
new ResizeObserver(render).observe(svg);
render();
