(function () {
  var SOURCE_KEYS = ['solar', 'wind', 'battery', 'grid'];
  var SOURCE_LABELS = { solar: 'Solar', wind: 'Wind', battery: 'Battery', grid: 'Grid' };
  var SOURCE_NUM = { solar: 1, wind: 2, battery: 3, grid: 4 };
  var COST_FACTOR = { solar: 0.03, wind: 0.04, battery: 0.06, grid: 0.15 };
  var CO2_FACTOR = { solar: 0.02, wind: 0.01, battery: 0.05, grid: 0.42 };

  var bulb = document.getElementById('bulb');
  var roomScene = document.getElementById('roomScene');
  var switchEl = document.getElementById('switch');
  var switchLabel = document.getElementById('switchLabel');
  var timeSlider = document.getElementById('time');
  var timeValue = document.getElementById('timeValue');
  var timeFill = document.getElementById('timeFill');
  var weatherSelect = document.getElementById('weather');
  var socSlider = document.getElementById('soc');
  var socValue = document.getElementById('socValue');
  var gridOutageSelect = document.getElementById('gridOutage');
  var batteryFill = document.getElementById('batteryFill');
  var batteryValue = document.getElementById('batteryValue');
  var fetchBtn = document.getElementById('fetchBtn');
  var resetBtn = document.getElementById('resetBtn');
  var playBtn = document.getElementById('playBtn');
  var stopBtn = document.getElementById('stopBtn');
  var compareToggle = document.getElementById('compareToggle');
  var autoWeatherToggle = document.getElementById('autoWeatherToggle');
  var statusBar = document.getElementById('statusBar');
  var outSource = document.getElementById('outSource');
  var outConf = document.getElementById('outConf');
  var confFill = document.getElementById('confFill');
  var outBattery = document.getElementById('outBattery');
  var outGrid = document.getElementById('outGrid');
  var outReason = document.getElementById('outReason');

  var chipPower = document.getElementById('chipPower');
  var chipWeather = document.getElementById('chipWeather');
  var chipSource = document.getElementById('chipSource');
  var chipConf = document.getElementById('chipConf');

  var explainSummary = document.getElementById('explainSummary');
  var factorWeather = document.getElementById('factorWeather');
  var factorTime = document.getElementById('factorTime');
  var factorSoc = document.getElementById('factorSoc');
  var factorCost = document.getElementById('factorCost');
  var factorWeatherVal = document.getElementById('factorWeatherVal');
  var factorTimeVal = document.getElementById('factorTimeVal');
  var factorSocVal = document.getElementById('factorSocVal');
  var factorCostVal = document.getElementById('factorCostVal');
  var nextBest = document.getElementById('nextBest');
  var confGap = document.getElementById('confGap');

  var comparePanel = document.getElementById('comparePanel');
  var cmpDrlSource = document.getElementById('cmpDrlSource');
  var cmpDrlConf = document.getElementById('cmpDrlConf');
  var cmpDrlGrid = document.getElementById('cmpDrlGrid');
  var cmpRuleSource = document.getElementById('cmpRuleSource');
  var cmpRuleConf = document.getElementById('cmpRuleConf');
  var cmpRuleGrid = document.getElementById('cmpRuleGrid');

  var kpiCost = document.getElementById('kpiCost');
  var kpiCo2 = document.getElementById('kpiCo2');
  var kpiSelf = document.getElementById('kpiSelf');
  var kpiGrid = document.getElementById('kpiGrid');
  var trendCost = document.getElementById('trendCost');
  var trendCo2 = document.getElementById('trendCo2');
  var trendSelf = document.getElementById('trendSelf');
  var trendGrid = document.getElementById('trendGrid');

  var DRL_API_URL = window.location.origin ? (window.location.origin + '/api/decision') : '';

  var state = {
    isOn: false,
    compareMode: false,
    currentSoc: 50,
    playbackHour: 0,
    playbackTimer: null,
    history: [],
    sourceMix: Array.from({ length: 24 }, function () { return { solar: 0, wind: 0, battery: 0, grid: 0 }; }),
    prevKpis: null,
    spark: { power: [], source: [], decision: [], conf: [] }
  };

  var trendChart = null;
  var sourceMixChart = null;
  var sparkPower = null;
  var sparkSource = null;
  var sparkDecision = null;
  var sparkConf = null;

  function formatTime(h) {
    var hh = Math.max(0, Math.min(23, Math.floor(Number(h))));
    return (hh < 10 ? '0' : '') + hh + ':00';
  }
  function updateTimeFill(hour) {
    if (!timeFill) return;
    var h = Math.max(0, Math.min(23, Number(hour)));
    timeFill.style.width = ((h / 23) * 100) + '%';
  }

  function normalizeSource(source) {
    var s = (source || '').toString().toLowerCase();
    if (SOURCE_KEYS.indexOf(s) >= 0) return s;
    return 'grid';
  }

  function setStatus(text) {
    statusBar.textContent = text;
  }

  function setBattery(pct) {
    var p = Math.max(0, Math.min(100, Math.round(Number(pct))));
    batteryFill.style.width = p + '%';
    batteryValue.textContent = p + '%';
    socValue.textContent = p + '%';
    socSlider.value = p;
    batteryFill.classList.remove('low', 'mid');
    if (p < 25) batteryFill.classList.add('low');
    else if (p < 60) batteryFill.classList.add('mid');
  }

  function updateAtmosphere() {
    var weather = weatherSelect.value;
    document.body.classList.remove('weather-sunny', 'weather-cloudy', 'weather-windy');
    document.body.classList.add('weather-' + weather);
    chipWeather.textContent = weather.charAt(0).toUpperCase() + weather.slice(1);
  }
  function updateOutsideLight(hour) {
    var h = Number(hour);
    var isNight = (h >= 19 || h <= 5);
    document.body.classList.toggle('night', isNight);
  }

  function currentInput() {
    return {
      hour: Number(timeSlider.value),
      weather: weatherSelect.value,
      soc: Number(state.currentSoc),
      outage: gridOutageSelect.value === 'on'
    };
  }

  function scheduledWeather(hour) {
    if (hour >= 6 && hour <= 10) return 'sunny';
    if (hour >= 11 && hour <= 15) return 'cloudy';
    if (hour >= 16 && hour <= 19) return 'windy';
    return 'cloudy';
  }

  function topTwo(scores) {
    var sorted = Object.keys(scores).map(function (k) { return { source: k, score: scores[k] }; });
    sorted.sort(function (a, b) { return b.score - a.score; });
    return { top: sorted[0], second: sorted[1] };
  }

  function confidenceFromGap(top, second) {
    var gap = Math.max(0, top.score - second.score);
    return Math.max(0.5, Math.min(0.97, 0.55 + Math.min(0.42, gap / 100)));
  }

  function computeScores(input) {
    var scores = { solar: 18, wind: 14, battery: 12, grid: 16 };
    if (input.weather === 'sunny') { scores.solar += 34; scores.wind -= 5; }
    if (input.weather === 'cloudy') { scores.solar -= 18; scores.grid += 11; }
    if (input.weather === 'windy') { scores.wind += 32; scores.solar -= 9; }

    if (input.hour >= 9 && input.hour <= 16) scores.solar += 15;
    if (input.hour >= 18 || input.hour <= 5) {
      scores.battery += 13;
      scores.grid += 6;
      scores.solar -= 8;
    }

    if (input.soc >= 75) scores.battery += 13;
    if (input.soc <= 25) { scores.battery -= 20; scores.grid += 8; }

    if (input.outage) {
      scores.grid = -100;
      scores.battery += 10;
      scores.wind += 4;
      scores.solar += 4;
    }
    return scores;
  }
  function nextSoc(soc, source, outage) {
    var delta = 0;
    if (source === 'battery') delta = -(8 + Math.random() * 6);
    if (source === 'solar') delta = 4 + Math.random() * 7;
    if (source === 'wind') delta = 3 + Math.random() * 6;
    if (source === 'grid' && !outage) delta = 1 + Math.random() * 3;
    return Math.max(5, Math.min(100, Math.round(soc + delta)));
  }

  function mockDecision(input) {
    var base = computeScores(input);
    var noisy = {
      solar: base.solar + (Math.random() * 4 - 2),
      wind: base.wind + (Math.random() * 4 - 2),
      battery: base.battery + (Math.random() * 4 - 2),
      grid: base.grid + (Math.random() * 4 - 2)
    };
    var rank = topTwo(noisy);
    var source = rank.top.source;

    return {
      energy_source: SOURCE_LABELS[source],
      confidence: confidenceFromGap(rank.top, rank.second),
      battery_level: nextSoc(input.soc, source, input.outage),
      grid_usage: source === 'grid',
      reason: 'Policy selected source from weather, time, battery SOC, and outage state.',
      meta: { scores: noisy, second: rank.second.source, gap: rank.top.score - rank.second.score }
    };
  }

  function ruleBasedDecision(input) {
    var source = 'grid';
    if (input.outage) {
      if (input.weather === 'sunny' && input.hour >= 9 && input.hour <= 16) source = 'solar';
      else if (input.weather === 'windy') source = 'wind';
      else source = input.soc > 20 ? 'battery' : 'wind';
    } else if (input.weather === 'sunny' && input.hour >= 8 && input.hour <= 17) source = 'solar';
    else if (input.weather === 'windy') source = 'wind';
    else if ((input.hour >= 22 || input.hour <= 5) && input.soc > 25) source = 'battery';

    return { source: source, confidence: source === 'grid' ? 0.7 : 0.78, grid_usage: source === 'grid' };
  }

  function requestDecision(input) {
    setStatus('Requesting DRL decision...');
    if (!DRL_API_URL) return Promise.resolve(mockDecision(input));

    var payload = {
      time_of_day: input.hour,
      weather: input.weather,
      soc: Math.max(0, Math.min(1, input.soc / 100)),
      grid_outage: input.outage
    };

    return fetch(DRL_API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    }).then(function (r) {
      return r.json().then(function (json) {
        if (!r.ok || json.error) throw new Error(json.error || 'API error');
        var source = normalizeSource(json.energy_source);
        var scores = computeScores(input);
        var rank = topTwo(scores);
        return {
          energy_source: SOURCE_LABELS[source],
          confidence: json.confidence != null ? Number(json.confidence) : confidenceFromGap(rank.top, rank.second),
          battery_level: json.battery_level != null ? Number(json.battery_level) : nextSoc(input.soc, source, input.outage),
          grid_usage: json.grid_usage != null ? !!json.grid_usage : source === 'grid',
          reason: json.reason || 'DRL agent decision from backend policy.',
          meta: { scores: scores, second: rank.second.source, gap: rank.top.score - rank.second.score }
        };
      });
    }).catch(function () {
      setStatus('Backend unavailable; using local policy mock.');
      return mockDecision(input);
    });
  }

  function updateExplain(input, decision) {
    var src = normalizeSource(decision.energy_source);
    var weatherW = src === 'solar' ? (input.weather === 'sunny' ? 86 : input.weather === 'cloudy' ? 32 : 48)
      : src === 'wind' ? (input.weather === 'windy' ? 90 : 36)
      : src === 'grid' ? (input.weather === 'cloudy' ? 72 : 55) : 46;
    var timeW = src === 'solar' ? ((input.hour >= 9 && input.hour <= 16) ? 84 : 25)
      : src === 'battery' ? ((input.hour >= 20 || input.hour <= 6) ? 78 : 44)
      : src === 'grid' ? ((input.hour >= 18 || input.hour <= 7) ? 68 : 50) : 60;
    var socW = src === 'battery' ? Math.max(20, Math.min(95, Math.round(input.soc)))
      : src === 'grid' ? (input.soc < 25 ? 72 : 45)
      : (input.soc > 65 ? 64 : 52);
    var ccW = src === 'solar' ? 92 : src === 'wind' ? 88 : src === 'battery' ? 69 : 28;

    factorWeather.style.width = weatherW + '%';
    factorTime.style.width = timeW + '%';
    factorSoc.style.width = socW + '%';
    factorCost.style.width = ccW + '%';
    factorWeatherVal.textContent = weatherW + '%';
    factorTimeVal.textContent = timeW + '%';
    factorSocVal.textContent = socW + '%';
    factorCostVal.textContent = ccW + '%';

    var scorePack = decision.meta && decision.meta.scores ? decision.meta.scores : computeScores(input);
    var rank = topTwo(scorePack);
    nextBest.textContent = SOURCE_LABELS[rank.second.source];
    confGap.textContent = Math.max(0, rank.top.score - rank.second.score).toFixed(1) + ' score points';
    explainSummary.textContent = 'Decision weighting for ' + SOURCE_LABELS[src] + ' at ' + formatTime(input.hour) + '.';
  }

  function updateCompare(drl, rule) {
    if (!state.compareMode || !rule) return;
    var s = normalizeSource(drl.energy_source);
    cmpDrlSource.textContent = 'Source: ' + SOURCE_LABELS[s];
    cmpDrlConf.textContent = 'Confidence: ' + Math.round((drl.confidence || 0) * 100) + '%';
    cmpDrlGrid.textContent = 'Grid usage: ' + (drl.grid_usage ? 'Yes' : 'No');
    cmpRuleSource.textContent = 'Source: ' + SOURCE_LABELS[rule.source];
    cmpRuleConf.textContent = 'Confidence: ' + Math.round((rule.confidence || 0) * 100) + '%';
    cmpRuleGrid.textContent = 'Grid usage: ' + (rule.grid_usage ? 'Yes' : 'No');
  }

  function applyDecision(decision) {
    var src = normalizeSource(decision.energy_source);
    var confPct = Math.round(Math.max(0, Math.min(1, Number(decision.confidence || 0))) * 100);

    outSource.textContent = SOURCE_LABELS[src];
    outSource.classList.remove('solar', 'wind', 'battery', 'grid');
    outSource.classList.add(src);
    outConf.textContent = confPct + '%';
    confFill.style.width = confPct + '%';
    outBattery.textContent = decision.battery_level + '%';
    outGrid.textContent = decision.grid_usage ? 'Yes' : 'No';
    outReason.textContent = decision.reason || '-';

    chipSource.textContent = SOURCE_LABELS[src];
    chipConf.textContent = confPct + '%';

    bulb.classList.remove('on', 'solar', 'wind', 'battery', 'grid');
    if (state.isOn) {
      bulb.classList.add('on');
      bulb.classList.add(src);
    }
  }
  function appendHistory(input, decision, rule) {
    var src = normalizeSource(decision.energy_source);
    state.history.push({
      step: state.history.length + 1,
      hour: input.hour,
      source: src,
      confidence: Number(decision.confidence || 0),
      battery: Number(decision.battery_level || state.currentSoc),
      grid: !!decision.grid_usage,
      cost: COST_FACTOR[src],
      co2: CO2_FACTOR[src],
      renewable: src !== 'grid',
      rule: rule || null,
      power: state.isOn ? 1 : 0
    });
    state.sourceMix[input.hour][src] += 1;
  }

  function kpiFromHistory(items) {
    if (!items.length) return { cost: 0, co2: 0, self: 0, grid: 0 };
    var totals = items.reduce(function (acc, r) {
      acc.cost += r.cost;
      acc.co2 += r.co2;
      if (r.renewable) acc.renew += 1;
      if (r.grid) acc.grid += 1;
      return acc;
    }, { cost: 0, co2: 0, renew: 0, grid: 0 });
    var scale = 24 / items.length;
    return {
      cost: totals.cost * scale,
      co2: totals.co2 * scale,
      self: (totals.renew / items.length) * 100,
      grid: (totals.grid / items.length) * 100
    };
  }

  function setTrend(node, curr, prev, lowerBetter) {
    if (!node) return;
    node.classList.remove('good', 'bad', 'neutral');
    if (prev == null) {
      node.classList.add('neutral');
      node.textContent = 'vs previous run: -';
      return;
    }
    var diff = curr - prev;
    if (Math.abs(diff) < 0.01) {
      node.classList.add('neutral');
      node.textContent = 'vs previous run: stable';
      return;
    }
    var better = lowerBetter ? diff < 0 : diff > 0;
    node.classList.add(better ? 'good' : 'bad');
    node.textContent = 'vs previous run: ' + (diff > 0 ? '? ' : '? ') + Math.abs(diff).toFixed(2);
  }

  function updateKpis() {
    if (!kpiCost) return; // KPI section removed from UI
    var curr = kpiFromHistory(state.history);
    kpiCost.textContent = '$' + curr.cost.toFixed(2) + '/day';
    kpiCo2.textContent = curr.co2.toFixed(2) + ' kg/day';
    kpiSelf.textContent = curr.self.toFixed(1) + '%';
    kpiGrid.textContent = curr.grid.toFixed(1) + '%';

    setTrend(trendCost, curr.cost, state.prevKpis && state.prevKpis.cost, true);
    setTrend(trendCo2, curr.co2, state.prevKpis && state.prevKpis.co2, true);
    setTrend(trendSelf, curr.self, state.prevKpis && state.prevKpis.self, false);
    setTrend(trendGrid, curr.grid, state.prevKpis && state.prevKpis.grid, true);
  }

  function sparkChart(id, color, min, max) {
    return new Chart(document.getElementById(id), {
      type: 'line',
      data: { labels: [], datasets: [{ data: [], borderColor: color, borderWidth: 1.6, pointRadius: 0, tension: 0.28 }] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false }, tooltip: { enabled: false } },
        scales: { x: { display: false }, y: { display: false, min: min, max: max } }
      }
    });
  }

  function initCharts() {
    if (typeof Chart === 'undefined') {
      setStatus('Chart.js unavailable; analytics disabled.');
      return;
    }

    trendChart = new Chart(document.getElementById('trendChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          { label: 'Confidence %', data: [], borderColor: '#67daf8', pointRadius: 2, tension: 0.25 },
          { label: 'Battery %', data: [], borderColor: '#7ade8f', pointRadius: 2, tension: 0.25 },
          { label: 'Grid Usage %', data: [], borderColor: '#f5b865', pointRadius: 2, stepped: true }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { labels: { color: '#cce2f5' } } },
        scales: {
          x: { ticks: { color: '#9db9d4' }, grid: { color: 'rgba(157,185,212,0.1)' } },
          y: { min: 0, max: 100, ticks: { color: '#9db9d4' }, grid: { color: 'rgba(157,185,212,0.1)' } }
        }
      }
    });

    sourceMixChart = new Chart(document.getElementById('sourceMixChart'), {
      type: 'bar',
      data: {
        labels: Array.from({ length: 24 }, function (_, i) { return i + ':00'; }),
        datasets: [
          { label: 'Solar', data: Array(24).fill(0), backgroundColor: 'rgba(255,213,107,0.8)' },
          { label: 'Wind', data: Array(24).fill(0), backgroundColor: 'rgba(211,242,255,0.8)' },
          { label: 'Battery', data: Array(24).fill(0), backgroundColor: 'rgba(255,188,115,0.8)' },
          { label: 'Grid', data: Array(24).fill(0), backgroundColor: 'rgba(146,190,230,0.8)' }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { labels: { color: '#cce2f5' } } },
        scales: {
          x: { stacked: true, ticks: { color: '#9db9d4', maxTicksLimit: 8 }, grid: { color: 'rgba(157,185,212,0.1)' } },
          y: { stacked: true, min: 0, max: 4, ticks: { color: '#9db9d4' }, grid: { color: 'rgba(157,185,212,0.1)' } }
        }
      }
    });

    sparkPower = sparkChart('sparkPower', '#74de93', 0, 1.1);
    sparkSource = sparkChart('sparkSource', '#9dd7ff', 1, 4.1);
    sparkDecision = sparkChart('sparkDecision', '#f4ca75', 1, 4.1);
    sparkConf = sparkChart('sparkConf', '#67daf8', 0, 100);
  }

  function pushSpark(arr, value, max) {
    arr.push(value);
    if (arr.length > max) arr.shift();
  }

  function updateSparks() {
    if (!sparkPower) return;
    sparkPower.data.labels = state.spark.power.map(function (_, i) { return i + 1; });
    sparkPower.data.datasets[0].data = state.spark.power;
    sparkPower.update();

    sparkSource.data.labels = state.spark.source.map(function (_, i) { return i + 1; });
    sparkSource.data.datasets[0].data = state.spark.source;
    sparkSource.update();

    sparkDecision.data.labels = state.spark.decision.map(function (_, i) { return i + 1; });
    sparkDecision.data.datasets[0].data = state.spark.decision;
    sparkDecision.update();

    sparkConf.data.labels = state.spark.conf.map(function (_, i) { return i + 1; });
    sparkConf.data.datasets[0].data = state.spark.conf;
    sparkConf.update();
  }

  function updateCharts() {
    if (!trendChart || !sourceMixChart) return;
    var recent = state.history.slice(-60);
    trendChart.data.labels = recent.map(function (r) { return 't' + r.step; });
    trendChart.data.datasets[0].data = recent.map(function (r) { return Math.round(r.confidence * 100); });
    trendChart.data.datasets[1].data = recent.map(function (r) { return r.battery; });
    trendChart.data.datasets[2].data = recent.map(function (r) { return r.grid ? 100 : 0; });
    trendChart.update();

    sourceMixChart.data.datasets[0].data = state.sourceMix.map(function (s) { return s.solar; });
    sourceMixChart.data.datasets[1].data = state.sourceMix.map(function (s) { return s.wind; });
    sourceMixChart.data.datasets[2].data = state.sourceMix.map(function (s) { return s.battery; });
    sourceMixChart.data.datasets[3].data = state.sourceMix.map(function (s) { return s.grid; });
    sourceMixChart.update();
  }
  function runDecision(mode) {
    if (!state.isOn) {
      setStatus('Turn power ON to run decisions.');
      return Promise.resolve(null);
    }

    var input = currentInput();
    return requestDecision(input).then(function (decision) {
      var src = normalizeSource(decision.energy_source);
      if (input.outage && src === 'grid') {
        decision.energy_source = SOURCE_LABELS[input.weather === 'windy' ? 'wind' : 'battery'];
        decision.grid_usage = false;
        decision.reason = 'Grid outage constraint applied; switched to non-grid source.';
      }

      state.currentSoc = Number(decision.battery_level);
      setBattery(state.currentSoc);
      applyDecision(decision);
      updateExplain(input, decision);

      var rule = state.compareMode ? ruleBasedDecision(input) : null;
      updateCompare(decision, rule);
      appendHistory(input, decision, rule);

      updateKpis();
      updateCharts();

      src = normalizeSource(decision.energy_source);
      pushSpark(state.spark.power, state.isOn ? 1 : 0, 24);
      pushSpark(state.spark.source, SOURCE_NUM[src], 24);
      pushSpark(state.spark.decision, SOURCE_NUM[src], 24);
      pushSpark(state.spark.conf, Math.round((decision.confidence || 0) * 100), 24);
      updateSparks();

      setStatus('Decision updated: ' + SOURCE_LABELS[src] + ' at ' + formatTime(input.hour) + '.');
      return decision;
    });
  }

  function clearDecision() {
    outSource.textContent = '-';
    outSource.classList.remove('solar', 'wind', 'battery', 'grid');
    outConf.textContent = '0%';
    confFill.style.width = '0%';
    outBattery.textContent = '-';
    outGrid.textContent = '-';
    outReason.textContent = '-';
    chipSource.textContent = '-';
    chipConf.textContent = '0%';
    bulb.classList.remove('on', 'solar', 'wind', 'battery', 'grid');
    explainSummary.textContent = 'Run a decision to inspect weighted factors.';
    [factorWeather, factorTime, factorSoc, factorCost].forEach(function (el) { el.style.width = '0%'; });
    [factorWeatherVal, factorTimeVal, factorSocVal, factorCostVal].forEach(function (el) { el.textContent = '0%'; });
    nextBest.textContent = '-';
    confGap.textContent = '-';
    cmpDrlSource.textContent = 'Source: -';
    cmpDrlConf.textContent = 'Confidence: -';
    cmpDrlGrid.textContent = 'Grid usage: -';
    cmpRuleSource.textContent = 'Source: -';
    cmpRuleConf.textContent = 'Confidence: -';
    cmpRuleGrid.textContent = 'Grid usage: -';
  }

  function resetSession(keepBaseline) {
    if (keepBaseline && state.history.length) state.prevKpis = kpiFromHistory(state.history);
    state.history = [];
    state.sourceMix = Array.from({ length: 24 }, function () { return { solar: 0, wind: 0, battery: 0, grid: 0 }; });
    state.spark = { power: [], source: [], decision: [], conf: [] };
    clearDecision();
    updateKpis();
    updateCharts();
    updateSparks();
  }

  function applyScenario(name) {
    var cfg = {
      peak: { hour: 19, weather: 'cloudy', soc: 34, outage: 'off', msg: 'Scenario loaded: Peak demand.' },
      cloudy: { hour: 18, weather: 'cloudy', soc: 58, outage: 'off', msg: 'Scenario loaded: Cloudy evening.' },
      low: { hour: 21, weather: 'windy', soc: 14, outage: 'off', msg: 'Scenario loaded: Battery low.' },
      outage: { hour: 14, weather: 'sunny', soc: 52, outage: 'on', msg: 'Scenario loaded: Grid outage.' }
    }[name];
    if (!cfg) return;
    timeSlider.value = cfg.hour;
    timeValue.textContent = formatTime(cfg.hour);
    updateTimeFill(cfg.hour);
    weatherSelect.value = cfg.weather;
    socSlider.value = cfg.soc;
    gridOutageSelect.value = cfg.outage;
    state.currentSoc = cfg.soc;
    setBattery(cfg.soc);
    updateAtmosphere();
    updateOutsideLight(cfg.hour);
    setStatus(cfg.msg);
  }

  function setPower(on) {
    state.isOn = on;
    switchEl.classList.toggle('on', on);
    switchEl.setAttribute('aria-checked', on ? 'true' : 'false');
    roomScene.classList.toggle('power-on', on);
    chipPower.textContent = on ? 'ON' : 'OFF';
    switchLabel.textContent = on ? 'Power ON' : 'Power';
    fetchBtn.disabled = !on;
    playBtn.disabled = !on;

    pushSpark(state.spark.power, on ? 1 : 0, 24);
    updateSparks();

    if (!on) {
      if (state.playbackTimer) stopPlayback(true);
      clearDecision();
      setStatus('Switch ON to request decision.');
    }
  }

  function stopPlayback(manual) {
    if (state.playbackTimer) {
      clearTimeout(state.playbackTimer);
      state.playbackTimer = null;
    }
    stopBtn.disabled = true;
    playBtn.disabled = !state.isOn;
    if (manual) setStatus('Playback stopped.');
  }

  function startPlayback() {
    if (!state.isOn || state.playbackTimer) return;
    resetSession(true);
    state.playbackHour = 0;
    playBtn.disabled = true;
    stopBtn.disabled = false;
    setStatus('Starting 24h playback...');

    function step() {
      if (state.playbackHour > 23) {
        stopPlayback(false);
        setStatus('24h playback completed. Next run compares KPI trends with this run.');
        return;
      }
      timeSlider.value = state.playbackHour;
      timeValue.textContent = formatTime(state.playbackHour);
      updateTimeFill(state.playbackHour);
      updateOutsideLight(state.playbackHour);
      if (autoWeatherToggle && autoWeatherToggle.checked) {
        weatherSelect.value = scheduledWeather(state.playbackHour);
        updateAtmosphere();
      }
      runDecision('playback').finally(function () {
        state.playbackHour += 1;
        state.playbackTimer = setTimeout(step, 550);
      });
    }
    step();
  }

  switchEl.addEventListener('click', function () { setPower(!state.isOn); });
  switchEl.addEventListener('keydown', function (e) {
    if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      setPower(!state.isOn);
    }
  });

  timeSlider.addEventListener('input', function () {
    timeValue.textContent = formatTime(this.value);
    updateTimeFill(this.value);
    updateOutsideLight(this.value);
  });
  weatherSelect.addEventListener('change', updateAtmosphere);
  gridOutageSelect.addEventListener('change', updateAtmosphere);
  socSlider.addEventListener('input', function () {
    state.currentSoc = Number(this.value);
    setBattery(state.currentSoc);
  });

  fetchBtn.addEventListener('click', function () { runDecision('manual'); });
  resetBtn.addEventListener('click', function () {
    resetSession(true);
    state.currentSoc = Number(socSlider.value);
    setBattery(state.currentSoc);
    setStatus('Session reset. Previous metrics kept for trend comparison.');
  });
  playBtn.addEventListener('click', startPlayback);
  stopBtn.addEventListener('click', function () { stopPlayback(true); });

  compareToggle.addEventListener('change', function () {
    state.compareMode = compareToggle.checked;
    comparePanel.classList.toggle('hidden', !state.compareMode);
    setStatus(state.compareMode ? 'Compare mode enabled.' : 'Compare mode disabled.');
  });

  Array.prototype.slice.call(document.querySelectorAll('.scenario')).forEach(function (btn) {
    btn.addEventListener('click', function () { applyScenario(btn.getAttribute('data-scenario')); });
  });

  function init() {
    timeValue.textContent = formatTime(timeSlider.value);
    updateTimeFill(timeSlider.value);
    updateOutsideLight(timeSlider.value);
    state.currentSoc = Number(socSlider.value);
    setBattery(state.currentSoc);
    updateAtmosphere();
    initCharts();
    updateKpis();
    fetchBtn.disabled = true;
    playBtn.disabled = true;
    stopBtn.disabled = true;
  }

  init();
})();
