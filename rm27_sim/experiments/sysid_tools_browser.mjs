import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile, access } from 'node:fs/promises';
import { dirname, basename, resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';


const args = process.argv.slice(2);
if (args.length !== 3 || args[1] !== '--out') {
    throw new Error('Usage: node sysid_tools_browser.mjs MANIFEST.json --out NEW_DIRECTORY');
}
const manifestPath = resolve(args[0]);
const output = resolve(args[2]);
const configuration = JSON.parse(await readFile(manifestPath, 'utf8'));
const batchPath = resolve(dirname(manifestPath), configuration.batch_manifest);
const batch = JSON.parse(await readFile(batchPath, 'utf8'));
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const json = async (name, value) => writeFile(join(output, name), JSON.stringify(value, null, 2) + '\n');
const ensure = (condition, message) => { if (!condition) throw new Error(message); };
try {
    await access(output);
    throw new Error('Output already exists; choose a new run directory');
} catch (error) {
    if (error.code !== 'ENOENT') throw error;
}
ensure(configuration.schema_version === 1 && batch.schema_version === 1, 'Unsupported manifest');
ensure(configuration.model.mass === batch.mass_kg, 'Mass differs from batch manifest');
const files = batch.logs.map(record => ({ ...record, path: resolve(dirname(batchPath), record.path) }));
const protectedFiles = Object.entries(batch.protected_sha256).map(([name, hash]) => [resolve(dirname(batchPath), name), hash]);
async function verifyInputs() {
    for (const [name, expected] of [...protectedFiles, ...files.map(record => [record.path, record.sha256])]) {
        ensure(sha256(await readFile(name)) === expected, `SHA-256 mismatch: ${name}`);
    }
}
for (const record of files) {
    const selected = [...record.fit, ...record.validation].sort((first, second) => first[0] - second[0]);
    ensure(selected.every(span => span.length === 2 && span.every(Number.isFinite) && span[0] < span[1]), 'Invalid spans');
    ensure(selected.every((span, index) => index === 0 || selected[index - 1][1] < span[0]), 'Fit/validation overlap');
}
for (const ids of Object.values(configuration.fit_roles)) {
    ensure(ids.length && ids.every(id => files.some(record => record.id === id)), 'Missing fit role');
}
await verifyInputs();
const playwrightModule = process.env.PLAYWRIGHT_MODULE;
const { chromium } = await import(playwrightModule ? pathToFileURL(resolve(playwrightModule)).href : 'playwright');
await mkdir(output, { recursive: true });
await json('settings.json', { ...configuration, batch_manifest: batchPath, logs: files });
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_PATH || undefined });
const context = await browser.newContext({ viewport: { width: 1400, height: 1000 }, ignoreHTTPSErrors: true });
const page = await context.newPage();
page.setDefaultTimeout(180000);
const assets = {};
const errors = [];
const dialogs = [];
const site = new URL(configuration.site_url);
let completed = false;
try {
    page.on('pageerror', error => { errors.push(String(error)); console.error(error); });
    page.on('dialog', async dialog => { dialogs.push(dialog.message()); console.error(dialog.message()); await dialog.dismiss(); });
    await context.route('**/*', async route => {
        const request = route.request();
        const url = new URL(request.url());
        if (url.origin !== site.origin) return route.abort();
        if (request.method() !== 'GET') {
            errors.push(`Blocked non-GET request: ${request.method()} ${url}`);
            return route.abort();
        }
        try {
            const relative = url.pathname === '/' ? 'index.html' : url.pathname.replace(/^\//, '');
            let response;
            let original;
            if (process.env.SYSID_SOURCE_DIR) {
                original = await readFile(resolve(process.env.SYSID_SOURCE_DIR, relative));
            } else {
                response = await route.fetch({ timeout:30000 });
                ensure(response.ok(), `Website asset failed: ${url} ${response.status()}`);
                original = await response.body();
            }
            const saved = join(output, 'webapp', relative);
            await mkdir(dirname(saved), { recursive: true });
            await writeFile(saved, original);
            assets[url.href] = { sha256: sha256(original), local: `webapp/${relative}` };
            let body = original;
            if (url.pathname === '/') {
                let html = original.toString('utf8');
                ensure(html.includes('const globals = {debug}') && html.includes('await globals.module;'), 'Website setup changed; review instrumentation');
                html = html.replace('const globals = {debug}', 'const globals = {debug}; window.__sysid = {globals, steps:{}, audit:[]}');
                html = html.replace(/const ([a-z_]+_step) = new /g, 'const $1 = window.__sysid.steps.$1 = new ');
                html = html.replace('await globals.module;', `
                    const audit = window.__sysid;
                    audit.steps.file_processing_step.registerListener({callback(event) {
                        if(event.event === 'files-processed') audit.files = event.data;
                    }});
                    audit.steps.find_tau_step.registerListener({callback(event) {
                        if(event.event === 'motor-model') {
                            audit.motor = event.data;
                            audit.audit.push({event:'motor-model',tau:event.data.T_m,
                                coefficients:event.data.motor_parameters.read(),rmse:event.data.motor_parameters.getRMSE()});
                        }
                    }});
                    audit.steps.estimate_inertia_step.registerListener({callback(event) {
                        if(event.event === 'inertia') {audit.inertia = event.data; audit.audit.push(event);}
                    }});
                    audit.steps.estimate_torque_coeff_step.registerListener({callback(event) {
                        if(event.event === 'k-tau') {audit.kTau = event.data; audit.audit.push(event);}
                    }});
                    await globals.module;`);
                body = Buffer.from(html);
                await writeFile(join(output, 'instrumented-index.html'), body);
            }
            if (response) {
                await route.fulfill({ response, body });
            } else {
                const mime = relative.endsWith('.wasm') ? 'application/wasm' : relative.endsWith('.js') || relative.endsWith('.mjs')
                    ? 'text/javascript' : relative.endsWith('.css') ? 'text/css' : relative.endsWith('.svg') ? 'image/svg+xml' : 'text/html';
                await route.fulfill({ status:200, contentType:mime, body });
            }
        } catch (error) {
            errors.push(String(error));
            await route.abort();
        }
    });
    await page.goto(site.href, { waitUntil: 'domcontentloaded', timeout: 120000 });
    await page.waitForFunction(() => window.__sysid?.steps.estimate_torque_coeff_step !== undefined);
    await page.evaluate(async () => { await window.__sysid.globals.module; });
    const wasm = Object.entries(assets).find(([url]) => url.endsWith('/output.wasm'));
    ensure(wasm && wasm[1].sha256 === configuration.expected_wasm_sha256, 'WASM version differs from pinned original');
    console.log('Original website and pinned WASM ready');
    await page.evaluate(() => { for (const details of document.querySelectorAll('details')) details.open = true; });
    await page.locator('textarea').fill(JSON.stringify(configuration.model, null, 2));
    await page.locator('input[value="Set Model"]').click();
    await page.evaluate(() => { for (const details of document.querySelectorAll('details')) details.open = true; });
    await page.locator('textarea').screenshot({ path: join(output, '01-model.png') });
    await page.locator('input[type=file]').setInputFiles(files.map(record => record.path));
    await page.waitForFunction(count => window.__sysid?.files?.names.length === count, files.length);
    console.log('Original website: files parsed');
    const trace = await page.evaluate(() => {
        const state = window.__sysid;
        return state.files.names.map((name, index) => {
            const data = state.files.flight_data[index]['actuator_motors_control[0]'];
            return {name, file:index, origin_s:data.timestamps[0], end_s:data.timestamps.at(-1), samples:data.timestamps.length};
        });
    });
    await json('file-order.json', trace);
    const ranges = {};
    for (const [role, ids] of Object.entries(configuration.fit_roles)) {
        ranges[role] = ids.flatMap(id => {
            const record = files.find(item => item.id === id);
            const loaded = trace.find(item => item.name === basename(record.path));
            ensure(loaded, `Website did not load ${record.path}`);
            return record.fit.map(([start, end]) => ({ flight: loaded.file, start: start + loaded.origin_s, end: end + loaded.origin_s }));
        });
    }
    await json('absolute-ranges.json', ranges);
    async function setRanges(stepName, spans) {
        await page.evaluate(({stepName, spans}) => {
            const step = window.__sysid.steps[stepName];
            step.setRanges(spans);
            const button = [...step.container.querySelectorAll('input')].find(element => element.value === 'Set Ranges');
            button.click();
        }, { stepName, spans });
    }
    await setRanges('pick_ranges_thrust_step', ranges.thrust);
    await page.waitForFunction(() => window.__sysid.steps.find_tau_step.thrust_timeframes !== null);
    await page.evaluate(settings => {
        const step = window.__sysid.steps.find_tau_step;
        step.exponent_checkboxes.forEach((checkbox, index) => checkbox.checked = settings.exponents[index]);
        step.start_range_input.value = settings.start_s;
        step.end_range_input.value = settings.end_s;
        step.step_range_input.value = settings.steps;
    }, configuration.tau_scan);
    await page.locator('input[value="Estimate Motor Model"]').click();
    await page.waitForFunction(() => window.__sysid.motor !== undefined);
    console.log('Original website: motor model complete');
    await page.evaluate(() => window.__sysid.steps.find_tau_step.parent.closest('details').open = true);
    await page.locator('details').filter({hasText: 'Estimate the Motor Model (Time Constant & Thrust Curve)'}).last().screenshot({path:join(output, '02-motor-model.png')});
    await page.evaluate(ratio => window.__sysid.steps.estimate_inertia_step.inertia_ratio_input.value = ratio, configuration.inertia_ratio);
    await setRanges('pick_ranges_inertia_roll_pitch_step', ranges.roll_pitch);
    await page.waitForFunction(() => window.__sysid.inertia !== undefined);
    console.log('Original website: inertia complete');
    await page.evaluate(() => window.__sysid.steps.estimate_inertia_step.parent.closest('details').open = true);
    await page.locator('details').filter({hasText:'Estimate the Inertia'}).last().screenshot({path:join(output, '03-inertia.png')});
    await setRanges('pick_ranges_inertia_yaw_step', ranges.yaw);
    await page.waitForFunction(() => window.__sysid.kTau !== undefined);
    console.log('Original website: yaw torque coefficient complete');
    await page.evaluate(() => window.__sysid.steps.estimate_torque_coeff_step.parent.closest('details').open = true);
    await page.locator('details').filter({hasText:'Estimate the Torque Coefficient (Yaw)'}).last().screenshot({path:join(output, '04-yaw.png')});
    const raw = await page.evaluate(() => {
        const state = window.__sysid;
        return {tau_s:state.motor.T_m, thrust_coefficients:state.motor.motor_parameters.read(),
                thrust_fit_rmse_N:state.motor.motor_parameters.getRMSE(), ...state.inertia, K_tau:state.kTau,
                scan:state.steps.find_tau_step.tau_plot.data.datasets[1].data, events:state.audit};
    });
    ensure(Object.values(raw).every(value => typeof value !== 'number' || Number.isFinite(value)), 'Nonfinite website result');
    await json('raw-result.json', raw);
    await writeFile(join(output, 'final-page.html'), await page.content());
    ensure(errors.length === 0 && dialogs.length === 0, 'Browser errors occurred; inspect browser-errors.json');
    await verifyInputs();
    await json('summary.json', { passed:true, passed_scope:'sysid.tools original browser workflow completed, NOT physical-model qualification',
        model_accuracy_status: 'NOT_QUALIFIED', physically_valid_inertia: raw.I_xx > 0 && raw.I_yy > 0 && raw.I_zz > 0,
        candidate_promoted:false, mode:'original_website_headless_browser', log_processing:'local browser FileReader; non-GET requests blocked',
        runner_sha256:sha256(await readFile(new URL(import.meta.url))), manifest_sha256:sha256(await readFile(manifestPath)),
        cached_original_sources:process.env.SYSID_SOURCE_DIR ? resolve(process.env.SYSID_SOURCE_DIR) : null,
        batch_manifest_sha256:sha256(await readFile(batchPath)), browser:browser.version(), playwright_module:playwrightModule || 'playwright',
        protected_sources:Object.fromEntries(protectedFiles), logs:Object.fromEntries(files.map(record => [record.path, record.sha256])),
        raw_result:raw, assets, instrumentation:'Only index.html exposes step references and adds event listeners. Original JS/WASM computations unchanged.',
        caveats:['Izz extrapolated from assumed inertia ratio, not independently identified.', 'Negative inertia is preserved; yaw coefficient dependent on it is not qualified.'] });
    const report = [
        '# sysid.tools 原網站完整流程', '',
        '**網站流程已完成；不代表這組動力學參數合格。未修改 132.6 g v0.1.0 或 142 g 預設。**', '',
        '本次由 Chromium 執行原網站的檔案選擇、讀檔、推力選段、馬達模型掃描、橫滾／俯仰慣量選段與偏航係數。',
        '只在頁面入口暴露步驟物件並監聽結果事件，未替換網站 JavaScript／WASM 的數值算法。',
        '原始來源保存於 webapp/，WASM SHA-256 已核對；日誌透過 FileReader 在瀏覽器本地處理，禁止非 GET 網路請求。', '',
        '## 輸入與選段', '',
        `質量 ${configuration.model.mass} kg，幾何：${configuration.geometry_provenance}。`,
        'FLU、PX4 馬達順序、推力與反扭矩方向見 [settings.json](settings.json)。原始日誌和兩版模型雜湊執行前後一致。',
        '網站依檔名排序，不能假設選檔先後就是馬達／飛行順序；實際對應見 [file-order.json](file-order.json)。',
        '設定的秒數以第一筆 actuator_motors 為零點，送到網站時加回各檔原始時間；[absolute-ranges.json](absolute-ranges.json) 保存實際送入範圍。', '',
        '| 用途 | 日誌 | 相對第一筆馬達指令的擬合秒數 |', '|---|---|---|'
    ];
    for (const [role, ids] of Object.entries(configuration.fit_roles)) {
        for (const id of ids) {
            const record = files.find(item => item.id === id);
            report.push(`| ${role} | ${basename(record.path)} | ${record.fit.map(span => span.join('–')).join('、')} |`);
        }
    }
    report.push('', '網站只用上列擬合段；五個留段未拿來重新估參。原網站沒有 MuJoCo 多秒重播功能，先前自建流程屬於後續驗證，不是它的替代品。', '',
        '## 原網站輸出', '',
        `- 馬達時間常數：${(raw.tau_s * 1000).toFixed(3)} ms；掃描 ${configuration.tau_scan.start_s}–${configuration.tau_scan.end_s} s，共 ${configuration.tau_scan.steps} 點。`,
        `- 每顆共同推力曲線係數 [常數、一次、二次]：${JSON.stringify(raw.thrust_coefficients[0])}，推力單位 N。`,
        `- 擬合段總推力 RMSE：${raw.thrust_fit_rmse_N.toPrecision(7)} N；這不是留段 RMSE。`,
        `- Ixx：${raw.I_xx.toExponential(8)} kg·m²。`, `- Iyy：${raw.I_yy.toExponential(8)} kg·m²。`,
        `- Izz：${raw.I_zz.toExponential(8)} kg·m²；由 2Izz/(Ixx+Iyy)=${configuration.inertia_ratio} 外推，不是獨立量測。`,
        `- K_tau 原 API 輸出：${raw.K_tau.toExponential(8)}。${raw.I_xx > 0 && raw.I_yy > 0 && raw.I_zz > 0 ? '慣量為正仍需留段驗證，尚非已校準的實機偏航係數。' : '因慣量不合格，不能當已校準的實機偏航係數。'}`, '',
        '完整數字、100 點掃描與三階段事件見 [raw-result.json](raw-result.json)；不是按下載按鈕取得的官方匯出格式，而是原頁面結果的無損 JSON 擷取。', '',
        '## 螢幕證據', '',
        '- [模型輸入](01-model.png)（完整設定以 settings.json 為準）。',
        '- [馬達時常與推力曲線](02-motor-model.png)。', '- [原網站慣量結果](03-inertia.png)。', '- [原網站偏航係數](04-yaw.png)。', '',
        raw.I_xx > 0 && raw.I_yy > 0 && raw.I_zz > 0
            ? '本次三軸慣量均為正，仍須獨立留段驗證；Izz 依設定比例外推，不能當獨立量測。不能把網站流程成功當成實機模型已辨識成功。'
            : '非正慣量原樣保留，不取絕對值、不用占位補齊，也不換選段直到出現正值。下一批新 ULog 應先檢查訊號與選段，再沿用此網站流程；不能把本次流程成功當成實機模型已辨識成功。');
    await writeFile(join(output, 'report.md'), report.join('\n') + '\n');
    completed = true;
} finally {
    await json('browser-errors.json', { completed, errors, dialogs });
    await browser.close();
}
