/* English, German and Turkish, plus an explanation of what each panel is for.
 *
 * Two jobs, and the second is the one that matters. The first is translation.
 * The second is that a dashboard with no explanation is a Rorschach test:
 * every panel here now says what it shows, how to read it, and what would
 * count as it being wrong.
 *
 * Technical vocabulary stays in the form each language's practitioners
 * actually use -- German keeps "Docking", "Score", "Budget", "Shortlist";
 * Turkish keeps "docking" and "posterior". Inventing native equivalents for
 * terms the readers already use in English would be less clear, not more.
 *
 * Driven by `tools/i18n_browser_test.js`, which asserts in a real browser that
 * no translated element renders blank, that the three languages genuinely
 * differ, that the explanations are substantial rather than labels, and that a
 * choice survives a reload. A translation table can be perfectly correct as a
 * data structure and still leave the page empty.
 *
 * (c) 2026 Arif Onur Alp. All rights reserved.
 */
(() => {
  "use strict";

  const STRINGS = {
    en: {
      _name: "English",

      title: "Docking Bench",
      lede:
        "A virtual-screening campaign and a real docking calculation, side by side. " +
        "The right-hand side spends a budget and decides what to measure next; the " +
        "left-hand side actually docks a molecule in your browser.",

      howto_title: "What this is, and how to read it",
      howto_intro:
        "Three panels, each answering a different question. None of them is a " +
        "prediction about any real compound — the chemistry is simulated except where " +
        "a panel says otherwise. What is real is the decision-making.",
      howto_dock_h: "1 · The docking engine, on the left",
      howto_dock_b:
        "Press <b>Redock crystal ligand</b> to run the honest test: the known ligand " +
        "is removed from the protein, and the engine has to find its position again " +
        "from scratch. Under about 2 Å counts as success. It succeeds roughly 8 times " +
        "in 10, and the 2 failures are shown too — a docking tool that never showed " +
        "you its failures would not be worth trusting.",
      howto_camp_h: "2 · The screening campaign, on the right",
      howto_camp_b:
        "A fixed budget, spent round by round. Each round the planner picks a method, " +
        "picks compounds, and pays for the measurements. Watch the <b>budget bar</b>: " +
        "cheap methods measure many compounds badly, expensive ones measure few " +
        "compounds well. The <b>shortlist</b> is what the campaign would actually hand " +
        "a chemist, with the true answer beside it so you can see what it got wrong.",
      howto_dec_h: "3 · What the campaign decided, below",
      howto_dec_b:
        "The part that is easy to miss. Two campaigns can measure the same compounds " +
        "and hand over different shortlists, because ranking what you measured is " +
        "itself a decision. This panel shows that decision being made three different " +
        "ways, and where each one goes wrong.",
      howto_caveat:
        "<b>What is simulated.</b> Affinity values come from a documented model of " +
        "molecular descriptors, not from a docking program — except in the " +
        "measured-score experiments, which use real AutoDock Vina output published " +
        "with MolPAL. Nothing here is a claim about any particular protein or compound.",

      struct_title: "Structure",
      btn_dock: "Dock selected compound",
      btn_validate: "Redock crystal ligand",
      btn_surface: "Pocket surface",
      btn_reset: "Reset view",

      camp_title: "Screening campaign",
      budget_went: "Where the budget went",
      shortlist_h: "Shortlist — what the campaign would hand a chemist",
      th_compound: "Compound",
      th_est: "Est.",
      th_true: "True",
      th_verdict: "Verdict",
      th_method: "Method",
      th_cost: "Cost",
      th_reason: "Reason rejected",
      th_measured: "Measured",
      th_posterior: "Posterior",
      th_really: "Really?",
      th_smiles: "SMILES",

      dec_title: "What the campaign decided",
      dec_lede:
        "Everything above shows what a campaign <i>found</i>. This shows what it " +
        "<i>decided</i> — and the decisions turn out to matter as much as the " +
        "measurements.",
      dec_1_h: "1 · Two ways to pick the shortlist, same evidence",
      dec_1_help:
        "<b>How to read this.</b> Both rules saw identical measurements. The first " +
        "ranks by the measured score; the second shrinks each score toward what a " +
        "model expects, so a compound with one lucky high reading gets pulled back " +
        "down. The table shows only the compounds the two rules disagree about. " +
        "<b>“Really?”</b> is the answer the campaign could not see.",
      dec_2_h: "2 · Does spending more always help?",
      dec_2_help:
        "<b>How to read this.</b> Each line is one ranking rule; across is budget, up " +
        "is how much of the true best the shortlist caught. A line should rise. " +
        "<b>Shaded segments are where it falls</b> — where measuring more compounds " +
        "made the shortlist worse. That is a real effect, not a bug, and it is the " +
        "open problem on this page.",
      dec_3_h: "3 · One budget, several candidate targets",
      dec_3_lede:
        "A target-discovery pipeline nominates far more proteins than anyone can " +
        "screen — the Hayat lab’s NephroAIX knowledge graph reports around 1,900 " +
        "disease-associated sub-networks. Something has to choose which ones get " +
        "compute, and today that choice is made once, before any screening evidence " +
        "exists. Here it is made every round, by an allocator that can watch campaigns " +
        "unfold and move the rest of the budget.",
      dec_3_help:
        "<b>How to read this.</b> Each bar is one candidate target; bar length is the " +
        "budget spent on it. Switch allocators with the buttons. Compare " +
        "<b>uniform</b>, which splits evenly, with <b>greedy_prior</b>, which spends " +
        "everything on the best-ranked target: greedy finds more in one place and " +
        "nothing anywhere else. Which is better depends on whether you wanted one good " +
        "answer or several.",
    },

    de: {
      _name: "Deutsch",

      title: "Docking Bench",
      lede:
        "Eine Virtual-Screening-Kampagne und eine echte Docking-Rechnung, " +
        "nebeneinander. Rechts wird ein Budget ausgegeben und entschieden, was als " +
        "Nächstes gemessen wird; links wird ein Molekül tatsächlich im Browser gedockt.",

      howto_title: "Was das ist und wie man es liest",
      howto_intro:
        "Drei Bereiche, die jeweils eine andere Frage beantworten. Keiner davon ist " +
        "eine Vorhersage über eine reale Verbindung — die Chemie ist simuliert, außer " +
        "wo ausdrücklich etwas anderes steht. Echt sind die Entscheidungen.",
      howto_dock_h: "1 · Die Docking-Engine, links",
      howto_dock_b:
        "<b>Kristallliganden neu docken</b> startet den ehrlichen Test: der bekannte " +
        "Ligand wird aus dem Protein entfernt, und die Engine muss seine Position von " +
        "Grund auf wiederfinden. Unter etwa 2 Å gilt als Erfolg. Das gelingt in rund 8 " +
        "von 10 Läufen — die 2 Fehlschläge werden ebenfalls gezeigt. Einem " +
        "Docking-Werkzeug, das seine Fehlschläge verschweigt, sollte man nicht trauen.",
      howto_camp_h: "2 · Die Screening-Kampagne, rechts",
      howto_camp_b:
        "Ein festes Budget, Runde für Runde ausgegeben. In jeder Runde wählt der Planer " +
        "eine Methode, wählt Verbindungen und bezahlt die Messungen. Achten Sie auf den " +
        "<b>Budget-Balken</b>: billige Methoden messen viele Verbindungen schlecht, " +
        "teure wenige Verbindungen gut. Die <b>Shortlist</b> ist das, was die Kampagne " +
        "einer Chemikerin tatsächlich übergeben würde — mit dem wahren Wert daneben, " +
        "damit sichtbar wird, was sie falsch eingeschätzt hat.",
      howto_dec_h: "3 · Was die Kampagne entschieden hat, unten",
      howto_dec_b:
        "Der Teil, den man leicht übersieht. Zwei Kampagnen können dieselben " +
        "Verbindungen messen und trotzdem unterschiedliche Shortlists übergeben, denn " +
        "das Sortieren des Gemessenen ist selbst eine Entscheidung. Hier wird diese " +
        "Entscheidung auf drei Arten getroffen — und gezeigt, wo jede davon danebenliegt.",
      howto_caveat:
        "<b>Was simuliert ist.</b> Die Affinitätswerte stammen aus einem dokumentierten " +
        "Modell molekularer Deskriptoren, nicht aus einem Docking-Programm — ausgenommen " +
        "die Experimente auf gemessenen Scores, die echte, mit MolPAL veröffentlichte " +
        "AutoDock-Vina-Ergebnisse verwenden. Nichts hier ist eine Aussage über ein " +
        "bestimmtes Protein oder Molekül.",

      struct_title: "Struktur",
      btn_dock: "Ausgewählte Verbindung docken",
      btn_validate: "Kristallliganden neu docken",
      btn_surface: "Taschenoberfläche",
      btn_reset: "Ansicht zurücksetzen",

      camp_title: "Screening-Kampagne",
      budget_went: "Wohin das Budget floss",
      shortlist_h: "Shortlist — was die Kampagne einer Chemikerin übergeben würde",
      th_compound: "Verbindung",
      th_est: "Schätzung",
      th_true: "Wahrer Wert",
      th_verdict: "Urteil",
      th_method: "Methode",
      th_cost: "Kosten",
      th_reason: "Ablehnungsgrund",
      th_measured: "Gemessen",
      th_posterior: "Posterior",
      th_really: "Wirklich?",
      th_smiles: "SMILES",

      dec_title: "Was die Kampagne entschieden hat",
      dec_lede:
        "Alles oben zeigt, was eine Kampagne <i>gefunden</i> hat. Hier steht, was sie " +
        "<i>entschieden</i> hat — und die Entscheidungen wiegen am Ende so schwer wie " +
        "die Messungen.",
      dec_1_h: "1 · Zwei Wege zur Shortlist, dieselbe Datenlage",
      dec_1_help:
        "<b>So liest man das.</b> Beide Regeln sahen identische Messungen. Die erste " +
        "sortiert nach dem gemessenen Score; die zweite zieht jeden Score zu dem hin, " +
        "was ein Modell erwartet — eine Verbindung mit einem glücklichen Ausreißer nach " +
        "oben wird dadurch wieder heruntergezogen. Die Tabelle zeigt nur die " +
        "Verbindungen, bei denen die beiden Regeln uneins sind. <b>„Wirklich?“</b> ist " +
        "die Antwort, die die Kampagne nicht sehen konnte.",
      dec_2_h: "2 · Hilft mehr Budget immer?",
      dec_2_help:
        "<b>So liest man das.</b> Jede Linie ist eine Sortierregel; nach rechts das " +
        "Budget, nach oben der Anteil der wirklich besten Verbindungen, den die " +
        "Shortlist erwischt hat. Eine Linie sollte steigen. <b>Schattierte Abschnitte " +
        "sind Stellen, an denen sie fällt</b> — wo mehr Messungen die Shortlist " +
        "verschlechtert haben. Das ist ein echter Effekt, kein Fehler, und es ist das " +
        "offene Problem auf dieser Seite.",
      dec_3_h: "3 · Ein Budget, mehrere Zielproteine",
      dec_3_lede:
        "Eine Target-Discovery-Pipeline nominiert weit mehr Proteine, als sich screenen " +
        "lassen — der NephroAIX-Wissensgraph des Hayat-Labs nennt rund 1.900 " +
        "krankheitsassoziierte Subnetzwerke. Irgendetwas muss auswählen, welche davon " +
        "Rechenzeit bekommen, und heute fällt diese Wahl einmalig, bevor irgendein " +
        "Screening-Ergebnis vorliegt. Hier fällt sie in jeder Runde neu — durch einen " +
        "Allokator, der den Kampagnen zusieht und das restliche Budget umverteilen kann.",
      dec_3_help:
        "<b>So liest man das.</b> Jeder Balken ist ein Zielprotein, die Länge das dafür " +
        "ausgegebene Budget. Mit den Schaltflächen wechselt man den Allokator. " +
        "Vergleichen Sie <b>uniform</b>, das gleichmäßig aufteilt, mit " +
        "<b>greedy_prior</b>, das alles auf das bestbewertete Ziel setzt: greedy findet " +
        "an einer Stelle mehr und sonst nirgends etwas. Was besser ist, hängt davon ab, " +
        "ob Sie eine gute Antwort wollten oder mehrere.",
    },

    tr: {
      _name: "Türkçe",

      title: "Docking Bench",
      lede:
        "Bir sanal tarama kampanyası ve gerçek bir docking hesabı, yan yana. Sağ taraf " +
        "bir bütçe harcar ve sırada neyin ölçüleceğine karar verir; sol taraf ise bir " +
        "molekülü doğrudan tarayıcınızda dock eder.",

      howto_title: "Bu nedir ve nasıl okunur",
      howto_intro:
        "Üç bölüm, her biri farklı bir soruyu yanıtlıyor. Hiçbiri gerçek bir bileşik " +
        "hakkında tahmin değildir — aksi yazmadıkça kimya simüle edilmiştir. Gerçek " +
        "olan, verilen kararlardır.",
      howto_dock_h: "1 · Docking motoru, solda",
      howto_dock_b:
        "<b>Kristal ligandı yeniden dock et</b> dürüst testi çalıştırır: bilinen ligand " +
        "proteinden çıkarılır ve motorun konumunu sıfırdan yeniden bulması gerekir. " +
        "Yaklaşık 2 Å altı başarı sayılır. 10 denemenin yaklaşık 8’inde başarılı olur — " +
        "başarısız olan 2 deneme de gösterilir. Başarısızlıklarını göstermeyen bir " +
        "docking aracına güvenilmez.",
      howto_camp_h: "2 · Tarama kampanyası, sağda",
      howto_camp_b:
        "Sabit bir bütçe, tur tur harcanır. Her turda planlayıcı bir yöntem seçer, " +
        "bileşikleri seçer ve ölçümlerin bedelini öder. <b>Bütçe çubuğuna</b> dikkat " +
        "edin: ucuz yöntemler çok sayıda bileşiği kötü ölçer, pahalı yöntemler az " +
        "sayıda bileşiği iyi ölçer. <b>Kısa liste</b>, kampanyanın bir kimyagere " +
        "gerçekten vereceği listedir — yanında gerçek değerle birlikte, böylece neyi " +
        "yanlış değerlendirdiği görülür.",
      howto_dec_h: "3 · Kampanyanın verdiği kararlar, aşağıda",
      howto_dec_b:
        "Gözden kaçması en kolay kısım. İki kampanya aynı bileşikleri ölçüp yine de " +
        "farklı kısa listeler verebilir, çünkü ölçtüğünü sıralamak başlı başına bir " +
        "karardır. Bu bölüm o kararın üç farklı biçimde verilişini ve her birinin " +
        "nerede yanıldığını gösterir.",
      howto_caveat:
        "<b>Neyin simüle olduğu.</b> Afinite değerleri bir docking programından değil, " +
        "moleküler tanımlayıcılara dayalı belgelenmiş bir modelden gelir — MolPAL ile " +
        "yayımlanmış gerçek AutoDock Vina çıktısını kullanan ölçülmüş skor deneyleri " +
        "hariç. Buradaki hiçbir şey belirli bir protein ya da molekül hakkında iddia " +
        "değildir.",

      struct_title: "Yapı",
      btn_dock: "Seçili bileşiği dock et",
      btn_validate: "Kristal ligandı yeniden dock et",
      btn_surface: "Cep yüzeyi",
      btn_reset: "Görünümü sıfırla",

      camp_title: "Tarama kampanyası",
      budget_went: "Bütçe nereye gitti",
      shortlist_h: "Kısa liste — kampanyanın bir kimyagere vereceği liste",
      th_compound: "Bileşik",
      th_est: "Tahmin",
      th_true: "Gerçek",
      th_verdict: "Karar",
      th_method: "Yöntem",
      th_cost: "Maliyet",
      th_reason: "Ret gerekçesi",
      th_measured: "Ölçülen",
      th_posterior: "Posterior",
      th_really: "Gerçekte?",
      th_smiles: "SMILES",

      dec_title: "Kampanyanın verdiği kararlar",
      dec_lede:
        "Yukarıdaki her şey kampanyanın ne <i>bulduğunu</i> gösterir. Burada ne " +
        "<i>karar verdiği</i> var — ve kararlar, sonuçta ölçümler kadar ağır basıyor.",
      dec_1_h: "1 · Kısa listeyi seçmenin iki yolu, aynı kanıt",
      dec_1_help:
        "<b>Nasıl okunur.</b> İki kural da aynı ölçümleri gördü. Birincisi ölçülen " +
        "skora göre sıralar; ikincisi her skoru modelin beklediği değere doğru çeker, " +
        "böylece tek bir şanslı yüksek okuma yakalamış bileşik aşağı çekilir. Tablo " +
        "yalnızca iki kuralın anlaşamadığı bileşikleri gösterir. <b>“Gerçekte?”</b> " +
        "sütunu, kampanyanın göremediği cevaptır.",
      dec_2_h: "2 · Daha fazla harcamak her zaman işe yarar mı?",
      dec_2_help:
        "<b>Nasıl okunur.</b> Her çizgi bir sıralama kuralı; yatay eksen bütçe, dikey " +
        "eksen kısa listenin gerçek en iyilerin ne kadarını yakaladığı. Bir çizginin " +
        "yükselmesi beklenir. <b>Gölgeli bölümler çizginin düştüğü yerlerdir</b> — daha " +
        "çok bileşik ölçmenin kısa listeyi kötüleştirdiği yerler. Bu bir hata değil, " +
        "gerçek bir etki ve bu sayfadaki açık problem.",
      dec_3_h: "3 · Tek bütçe, birden çok aday hedef",
      dec_3_lede:
        "Bir hedef keşif hattı, taranabilecek olandan çok daha fazla protein önerir — " +
        "Hayat laboratuvarının NephroAIX bilgi grafiği yaklaşık 1.900 hastalıkla " +
        "ilişkili alt ağ bildiriyor. Hangilerine işlem gücü ayrılacağına birinin karar " +
        "vermesi gerekir ve bugün bu karar, herhangi bir tarama kanıtı oluşmadan önce " +
        "bir kez veriliyor. Burada ise her turda yeniden veriliyor: kampanyaları izleyip " +
        "kalan bütçeyi kaydırabilen bir dağıtıcı tarafından.",
      dec_3_help:
        "<b>Nasıl okunur.</b> Her çubuk bir aday hedef, uzunluğu ona harcanan bütçe. " +
        "Düğmelerle dağıtıcılar arasında geçiş yapın. <b>uniform</b> (eşit böl) ile " +
        "<b>greedy_prior</b> (hepsini en yüksek sıradaki hedefe harca) karşılaştırın: " +
        "greedy tek bir yerde daha çok bulur, başka hiçbir yerde bir şey bulamaz. " +
        "Hangisinin daha iyi olduğu, tek bir iyi cevap mı yoksa birkaç cevap mı " +
        "istediğinize bağlıdır.",
    },
  };

  const FALLBACK = "en";
  const KEY = "dockingbench.lang";

  function detect() {
    try {
      const saved = localStorage.getItem(KEY);
      if (saved && STRINGS[saved]) return saved;
    } catch { /* storage may be unavailable or throw; a default is fine */ }
    const nav = (navigator.languages || [navigator.language || ""])
      .map((l) => String(l).slice(0, 2).toLowerCase());
    return nav.find((l) => STRINGS[l]) || FALLBACK;
  }

  let current = detect();

  const t = (key) => {
    const table = STRINGS[current] || STRINGS[FALLBACK];
    return table[key] ?? STRINGS[FALLBACK][key] ?? key;
  };

  function apply() {
    document.documentElement.lang = current;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.getAttribute("data-i18n"));
    });
    // Markup, and only ever from the table above -- never from fetched data.
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      el.innerHTML = t(el.getAttribute("data-i18n-html"));
    });
    document.querySelectorAll("#langPicker button").forEach((b) => {
      b.className = b.dataset.lang === current ? "sel" : "";
    });
    // Panels that render from fetched data redraw themselves on this.
    document.dispatchEvent(new CustomEvent("languagechange", { detail: current }));
  }

  function setLanguage(lang) {
    if (!STRINGS[lang]) return;
    current = lang;
    try { localStorage.setItem(KEY, lang); } catch { /* not worth failing over */ }
    apply();
  }

  function buildPicker() {
    const host = document.getElementById("langPicker");
    if (!host) return;
    host.replaceChildren();
    for (const [code, table] of Object.entries(STRINGS)) {
      const b = document.createElement("button");
      b.textContent = table._name;
      b.dataset.lang = code;
      b.addEventListener("click", () => setLanguage(code));
      host.appendChild(b);
    }
  }

  window.i18n = {
    t, setLanguage,
    get language() { return current; },
    languages: Object.keys(STRINGS),
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => { buildPicker(); apply(); });
  } else {
    buildPicker();
    apply();
  }
})();
