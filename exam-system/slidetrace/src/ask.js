"use strict";
const $ = selector => document.querySelector(selector);
const form = $("form");
const source = $("#source"), page = $("#page"), half = $("#half");
const statusLine = $("#status");
const model = $("#model");

async function loadCatalog() {
  const config = await (await fetch("/config")).json();
  for (const name of config.files) source.add(new Option(name, name));
  if (config.files.length === 1) {
    source.selectedIndex = 1;
    page.disabled = false;
  }
  for (const [key, name] of Object.entries(config.models)) model.add(new Option(name, key));
  model.value = "8b";
  $("#catalog").textContent = config.count + " 张可检索幻灯片 · " +
    (config.hybrid ? "语义 + 关键词" : "关键词检索");
  statusLine.textContent = config.warning;
}

source.onchange = () => {
  page.value = half.value = "";
  page.disabled = !source.value;
  half.disabled = true;
};
page.oninput = () => {
  half.disabled = !page.value;
  if (half.disabled) half.value = "";
};

function append(parent, tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  parent.append(el);
  return el;
}

function addPage(hit, index, used) {
  const section = append($("#pages"), "details", "");
  section.open = index === 0;
  const label = "[" + (index + 1) + "] " + hit.source + " · PDF 第 " + hit.page + " 页" + hit.half;
  append(section, "summary", label + (index < used ? "　已参考" : ""));
  append(section, "pre", hit.text);
  if (hit.pdf === undefined) return;
  const link = append(section, "a", "打开原 PDF");
  link.href = "/pdf/" + hit.pdf + "#page=" + hit.page;
  link.target = "_blank";
  link.rel = "noopener";
  const button = append(section, "button", "预览原页");
  button.onclick = () => {
    button.disabled = true;
    const box = append(section, "div", "");
    box.className = "preview";
    const image = new Image();
    image.alt = label;
    image.onload = () => {
      if (hit.half) {
        box.style.aspectRatio = (2 * image.naturalWidth) + "/" + image.naturalHeight;
        if (hit.half === "下半页") image.style.transform = "translateY(-50%)";
      }
      box.append(image);
      button.remove();
    };
    image.onerror = () => { button.replaceWith("预览失败，请打开原 PDF。"); };
    image.src = "/preview/" + hit.pdf + "/" + hit.page;
  };
}

form.onsubmit = async event => {
  event.preventDefault();
  const action = event.submitter?.value || "ask";
  const data = {
    action, q: $("#question").value.trim(), source: source.value, page: page.value,
    half: half.value, model: model.value, tools: $("#tools").checked
  };
  $("article").hidden = true;
  $("#pages").replaceChildren();
  statusLine.textContent = action === "ask" ? "正在本机检索并回答…" : "正在检索…";
  const buttons = form.querySelectorAll("button");
  buttons.forEach(button => { button.disabled = true; });
  try {
    const response = await fetch("/query", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    statusLine.textContent = [result.method, result.seconds + " 秒", result.warning].filter(Boolean).join(" · ");
    if (result.answer) {
      $("article").hidden = false;
      $("#mode").textContent = result.mode || "检索结果";
      $("#answer").textContent = [result.answer, result.math].filter(Boolean).join("\n\n");
    }
    result.hits.forEach((hit, i) => addPage(hit, i, result.used));
  } catch (error) {
    statusLine.textContent = error.message || "本机服务未响应。";
  } finally {
    buttons.forEach(button => { button.disabled = false; });
  }
};

loadCatalog().catch(() => { statusLine.textContent = "无法读取本机课件目录。"; });
