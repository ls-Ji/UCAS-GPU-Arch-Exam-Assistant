function normalize(text) {
  return text.normalize("NFKC").toLowerCase();
}

function vocabulary(text) {
  const words = normalize(text).match(/[a-z0-9_]+|\p{Script=Han}+/gu) ?? [];
  const terms = new Set();
  for (const word of words) {
    if (!/\p{Script=Han}/u.test(word)) {
      if (word.length > 1) terms.add(word);
      continue;
    }
    const characters = Array.from(word);
    for (let position = 0; position < characters.length - 1; position++) {
      terms.add(characters[position] + characters[position + 1]);
    }
    if (characters.length === 1) terms.add(word);
  }
  return terms;
}

function makeSearch(pages) {
  const index = pages.map(page => {
    const text = normalize(page.text);
    return { page, text, terms: vocabulary(text) };
  });
  const commonCounts = new Map();
  for (const record of index) {
    for (const term of record.terms) {
      commonCounts.set(term, (commonCounts.get(term) ?? 0) + 1);
    }
  }
  const sources = new Map(pages.map(page => [normalize(page.source), page.source]));

  return (query, selectedSource = "") => {
    const mentionedSource = Array.from(query.matchAll(/《([^》]+)》/g))
      .map(match => sources.get(normalize(match[1].trim())))
      .find(Boolean);
    const source = selectedSource || mentionedSource;
    let keywords = normalize(query).replace(/《[^》]+》/g, " ");
    if (source) keywords = keywords.replaceAll(normalize(source), " ");
    keywords = keywords.replace(
      /请问|请用|请根据|根据|帮我|回答|原始|注明|简短|要点|页码|给出|哪四个|哪些|需要满足|是什么|什么是/g,
      " "
    );
    const terms = vocabulary(keywords);
    const phrases = (keywords.match(/[a-z][\w]*(?:\s+[a-z][\w]*)+/g) ?? [])
      .map(phrase => phrase.replace(/\s+/g, " "));
    if (!terms.size) return [];

    const results = [];
    for (const record of index) {
      if (source && record.page.source !== source) continue;
      let score = 0;
      for (const term of terms) {
        if (record.terms.has(term)) {
          score += Math.log(1 + index.length / (1 + commonCounts.get(term)));
        }
      }
      for (const phrase of phrases) {
        if (record.text.includes(phrase)) score += 12;
      }
      if (score > 0) results.push({ ...record.page, score });
    }
    return results.sort((left, right) =>
      right.score - left.score
      || left.source.localeCompare(right.source, "zh")
      || left.page - right.page
    );
  };
}

function mountSearch() {
  const pages = JSON.parse(document.querySelector("#slide-data").textContent);
  const search = makeSearch(pages);
  const form = document.querySelector("#search");
  const query = document.querySelector("#query");
  const source = document.querySelector("#source");
  const resultList = document.querySelector("#results");
  const summary = document.querySelector("#summary");

  for (const name of [...new Set(pages.map(page => page.source))]) {
    source.add(new Option(name, name));
  }

  function showResults() {
    const keywords = query.value.trim();
    resultList.replaceChildren();
    if (!keywords) {
      summary.textContent = "输入关键词查找原始课件页面。";
      return;
    }
    const matches = search(keywords, source.value);
    summary.textContent = matches.length
      ? "按匹配度显示最相关的课件页。"
      : "未找到匹配的课件页，试试更短的关键词。";
    for (const [index, page] of matches.slice(0, 8).entries()) {
      const result = document.createElement("details");
      result.open = index === 0;
      const title = document.createElement("summary");
      title.textContent = page.source + " · PDF 第 " + page.page + " 页" + page.half;
      result.append(title);
      if (page.url?.startsWith("file://")) {
        const link = document.createElement("a");
        link.href = page.url;
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = "打开原 PDF";
        result.append(link);
      }
      const excerpt = document.createElement("pre");
      excerpt.textContent = page.text;
      result.append(excerpt);
      resultList.append(result);
    }
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    showResults();
  });
  source.addEventListener("change", showResults);
  document.querySelector("#example").addEventListener("click", () => {
    source.value = "";
    query.value = "共享内存 bank conflict";
    showResults();
  });

  const initialQuery = new URLSearchParams(window.location.search).get("q");
  if (initialQuery) {
    query.value = initialQuery;
    showResults();
  }
}

if (typeof document !== "undefined") mountSearch();
if (typeof module !== "undefined") module.exports = { makeSearch };
