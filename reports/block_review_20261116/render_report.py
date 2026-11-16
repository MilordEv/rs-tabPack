"""Create a standalone HTML report from analysis.json and the reviewed figures."""
import base64
import html
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
D = json.loads((OUT / 'analysis.json').read_text())


def image(name, caption):
    raw = base64.b64encode((OUT / name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{raw}" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>'


def table(headers, rows):
    return '<div class="table"><table><thead><tr>' + ''.join(f'<th>{x}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def src(path, line=None):
    label = path + (f':{line}' if line else '')
    return f'<a class="source" href="../../{path}">{label}</a>'


cal_rows = [[r['main_seed'],r['models'],f"{r['mean']:.6f} ± {r['sd']:.6f}",f"{r['seconds']:.1f}",f"{r['memory']:.1f}"] for r in D['california']]
higgs_rows = [[r['models'],f"{r['mean']:.6f} ± {r['sd']:.6f}",f"{r['seconds']:.1f}",f"{r['memory']:.1f}",f"{r['retraining_seconds']:.1f}"] for r in D['higgs']]
names = {'relu':'ReLU, 384','gelu':'GELU, 384','silu':'SiLU, 384','width_256':'ReLU, 256','width_512':'ReLU, 512','single_matched':'Одна MLP, параметры сопоставлены'}
arch_rows = [[names[r['variant']],f"{r['mean']:.6f} ± {r['sd']:.6f}", '—' if r['variant']=='relu' else f"{r['mean_delta']:+.6f}", '—' if r['variant']=='relu' else str(sum(x<0 for x in r['paired_deltas'])) + '/3'] for r in D['architecture_summary']]
cal16, _, cal64 = D['california_paired_aggregate']
hg = sorted(D['higgs'],key=lambda r:r['models'])
cal_relative = 100*(cal16['mean']-cal64['mean'])/cal16['mean']
higgs_pp = 100*(hg[2]['mean']-hg[0]['mean'])
total_cal = sum(r['seconds']+r['retraining_seconds'] for r in D['california'])/60
total_higgs = sum(r['seconds']+r['retraining_seconds'] for r in D['higgs'])/60

protocol = '''<figure class="diagram"><svg viewBox="0 0 1080 355" role="img" aria-label="Схема протокола экспериментов">
<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#50718d"/></marker></defs>
<g font-family="Arial,sans-serif" font-size="17" text-anchor="middle" fill="#18374c">
<rect x="20" y="25" width="240" height="90" rx="12" fill="#edf4f9"/><text x="140" y="59">Фиксированные split</text><text x="140" y="86">Предобработка по train</text>
<rect x="310" y="25" width="290" height="90" rx="12" fill="#edf4f9"/><text x="455" y="59">Обучить N кандидатов</text><text x="455" y="86">N = 16 / 32 / 64</text>
<rect x="650" y="25" width="410" height="90" rx="12" fill="#e6f4f0"/><text x="855" y="59">Отобрать ансамбль на validation</text><text x="855" y="86">Сохранить конфигурации и историю</text>
<path d="M260,70 H300" fill="none" stroke="#50718d" stroke-width="2.5" marker-end="url(#arrow)"/>
<path d="M600,70 H640" fill="none" stroke="#50718d" stroke-width="2.5" marker-end="url(#arrow)"/>
<path d="M855,115 V155 H455 V185" fill="none" stroke="#50718d" stroke-width="2.5" marker-end="url(#arrow)"/>
<rect x="310" y="190" width="290" height="90" rx="12" fill="#edf4f9"/><text x="455" y="225">Повторить обучение</text><text x="455" y="252">выбранных HP: seed 1 / 2 / 3</text>
<rect x="650" y="190" width="410" height="90" rx="12" fill="#fff3df"/><text x="855" y="225">Оценить test и сохранить predictions</text><text x="855" y="252">Среднее ± SD внутри одного отбора</text>
<path d="M600,235 H640" fill="none" stroke="#50718d" stroke-width="2.5" marker-end="url(#arrow)"/>
<text x="540" y="325" font-size="16">Независимый main seed повторяет весь верхний путь; retraining seed — только нижний</text>
</g></svg><figcaption>Протокол основного блока. В повторном обучении выбранных конфигураций validation снова управляет остановкой и ансамблем. Три retraining seed не заменяют три полных независимых отбора.</figcaption></figure>'''

body = f'''
<header><p class="eyebrow">RESEARCH SEMINAR · TABPACK · РЕВЬЮ ТЕКУЩЕГО БЛОКА</p>
<h1>Что проверяли, что сделали<br>и какие результаты получили</h1>
<p class="lead">Получена проверяемая тенденция: увеличение числа исходных моделей улучшило качество в выполненных сравнениях и увеличило стоимость обучения. Архитектурное расширение выполнено как небольшой пилот. Полная воспроизводимость отдельных California T4-запусков пока не обеспечена.</p>
<p class="meta">Срез: 16 ноября 2026 · Локальные артефакты и код rs-tabPack · Новое обучение при ревью не запускалось</p></header>

<section class="summary"><h2>Главные результаты</h2><div class="cards">
<div><span class="number">−{cal_relative:.2f}%</span><b>RMSE California, 64 против 16</b><p>Среднее двух парных отборов. Время основного обучения ×{cal64['seconds']/cal16['seconds']:.2f}, выделенная память ×{cal64['memory']/cal16['memory']:.2f}.</p></div>
<div><span class="number">+{higgs_pp:.3f} п.п.</span><b>Accuracy Higgs, 64 против 16</b><p>Один отбор на размер. Время ×{hg[2]['seconds']/hg[0]['seconds']:.2f}, выделенная память ×{hg[2]['memory']/hg[0]['memory']:.2f}.</p></div>
<div><span class="number">18</span><b>уникальных архитектурных результатов</b><p>Шесть вариантов × три полных парных запуска. Две исходные модели, один датасет, Apple MPS.</p></div>
</div><p>Это описательные результаты имеющихся запусков. Малое число независимых отборов не позволяет заявлять универсальное превосходство или статистически установленный эффект.</p></section>

<nav><a href="#work">Что делали</a><a href="#done">Что сделали</a><a href="#results">Результаты</a><a href="#review">Замечания ревью</a><a href="#evidence">Доказательства и файлы</a></nav>

<section id="work"><h2>1. Что делали</h2>
<p><b>Основной вопрос:</b> как число исходных MLP-кандидатов в TabPack† влияет на качество итогового ансамбля, время обучения и память. Согласованный масштаб — Tier 3, California Housing и Higgs Small. Архитектуры остаются отдельным обязательным расширением основного вопроса.</p>
{table(['Блок','Что изменяли','Что фиксировали','Единица повторения'],[
['California, T4','16 / 32 / 64 кандидата','Авторская реализация, split, предобработка, ширина 384; вложенные HP-пулы для seed 10 и 20','Два полных парных отбора; затем 3 retraining на ячейку. Дополнительно 64 модели, main seed 0'],
['Higgs, T4','16 / 32 / 64 кандидата','Авторская реализация, split, train-only quantile, ширина 384, main seed 0','Один отбор на размер; затем 3 retraining'],
['Архитектуры, MPS','ReLU / GELU / SiLU; ширина 256 / 384 / 512; одна MLP','California, 2 кандидата, общий split, preprocessing seed 0, одни HP и seed внутри пары','Три независимых полных запуска, main seed 0 / 1 / 2']])}
{protocol}
<p>California: 13 209 / 3 303 / 4 128 объектов в train / validation / test; Higgs: 62 751 / 15 688 / 19 610. Преобразования оцениваются по train; validation используется для отбора и остановки. В просмотренных путях кода test не передаётся в обучение. Предобработка восстановлена в стиле TabM; точное совпадение с протоколом статьи не установлено.</p>
<p class="sources">Источники: {src('src/seminar_tabpack.py')}, {src('src/higgs_experiment.py',38)}, {src('scripts/run_higgs.py',210)}, {src('scripts/run_architecture_study.py',151)}.</p></section>

<section id="done"><h2>2. Что сделали</h2>
{table(['Результат работы','Подтверждение','Статус'],[
['Подготовили запуск и сохранение исследований','Скрипты scale / Higgs / architecture; конфигурации, seed, hashes и версии окружения','Реализовано; точный исторический код California сохранён не полностью'],
['Выполнили основной T4-блок','7 конфигураций California и 3 конфигурации Higgs, по 3 повторных обучения','Артефакты доступны локально'],
['Выполнили архитектурное расширение','18 уникальных variant × seed результатов; повтор ReLU в другом job дал те же predictions','Завершён пилот из двух кандидатов'],
['Проверили сохранённые метрики','21 RMSE California, 9 accuracy Higgs, 21 архитектурный файл predictions с повтором ReLU','Пересчитаны; test labels совпали с исходными split'],
['Проверили целостность','SHA-256 и CRC обоих T4 ZIP, 15 Higgs manifests, 27 архитектурных manifests, 7 California selection hashes','Доступные проверки прошли'],
['Устранили ложное отклонение float32 log loss','Допуск 1e-7 только для float32; исходные метрики не редактировались','9 сохранённых evaluations приняты; изменение log loss на 0.001 отклонено'],
['Проверили собственные модель и оптимизатор','Последний запуск: 18 тестов, 17 успешных и 1 ожидаемое исключение BF16','Частичное численное совпадение; полная эквивалентность не доказана'],
['Обновили материалы','README, журналы, таблицы результатов, редактируемая презентация','PDF в репозитории остался предыдущим снимком']])}
<p>Перенос через встроенный браузер и подключение Google Диска не дали подтверждённой копии. Архивы были скачаны пользователем, после чего скопированы в <code>results/archives</code> и проверены локально. На момент ревью изменения и новые материалы находятся в рабочей копии и не закоммичены; отправку на GitHub мы не подтверждаем.</p>
<p>В этом ревью повторно проверены метрики и доступные манифесты, сформированы графики и машинная сводка. Исследовательский код в ходе самого ревью не менялся.</p></section>

<section id="results"><h2>3. Результаты основного вопроса</h2>
{image('01_quality.png','Точки — средняя test-метрика по трём повторным обучениям выбранных конфигураций; усы — population SD (ddof=0), не доверительный интервал. Сравнение California показано отдельно для двух независимых main seed.')}
<h3>California Housing: направление совпало в двух отборах</h3>
{table(['Main seed','Исходных моделей','Test RMSE, mean ± SD','Main train, с','Peak allocated, MiB'],cal_rows)}
<p>Для <b>seed 10</b> переход 16 → 64 уменьшил RMSE на <b>0.005401</b>; для <b>seed 20</b> — на <b>0.004690</b>. Средние по двум отборам: 16 моделей — <b>0.421243</b>, 32 — <b>0.418383</b>, 64 — <b>0.416197</b>. Увеличение 16 → 32 также улучшило обе пары, но величина изменения заметно зависит от отбора.</p>
<p>Пулы конфигураций вложены: 16 — первые 16 конфигураций из 32, а 32 — первые 32 из 64 при одном main seed. Это делает сравнение размеров более содержательным. Отдельная 64-модельная точка seed 0 служит дополнительным наблюдением; в полученном архиве нет соответствующих 16/32 точек этого seed. Поэтому <b>полной матрицы 3 seed × 3 размера в этом архиве нет</b>.</p>
<p>Ранее сохранённые T4-результаты 16/32 (0.420049 / 0.419241) и отдельные MPS-прогоны не объединялись с этой парной серией: у них иной контекст происхождения, а MPS дополнительно использует CPU fallback. Текущая документация пока не выводит полную новую T4-таблицу; она приведена здесь по архиву.</p>
<h3>Higgs Small: качество выросло вместе со стоимостью</h3>
{table(['Исходных моделей','Accuracy, mean ± SD','Main train, с','Peak allocated, MiB','Сумма 3 retraining, с'],higgs_rows)}
<p>64 модели дали <b>73.306%</b> accuracy против <b>72.949%</b> для 16. Разница — <b>+0.357 процентного пункта</b>. Все три повторных обучения используют конфигурации из одного исходного отбора на каждый размер. Они показывают вариацию повторного обучения, но не вариацию всей процедуры поиска.</p>
{image('02_cost.png','Обе серии измерены на Tesla T4. Для California показано среднее по main seed 10 и 20. Размеры датасетов различны: график показывает рост стоимости внутри каждой серии и не является сравнением эффективности задач между собой.')}
<p><b>Что именно измерено:</b> основное обучение вместе с отбором, с синхронизацией устройства; отдельно сохраняется время повторных обучений. Это не полное время от пустого Colab до готового результата. Peak allocated — память, выделенная PyTorch CUDA allocator, а не вся VRAM процесса. Peak reserved может наследовать кэш предыдущих стадий.</p>
<p>Сумма зарегистрированных main и retraining стадий: около <b>{total_cal:.1f} мин</b> для семи California-конфигураций и <b>{total_higgs:.1f} мин</b> для трёх Higgs-конфигураций. Это сумма измеренных стадий, исключающая подготовку, загрузки и другие накладные расходы; она не равна длительности всей работы в реальном времени.</p>
<h3>Сопоставление со статьёй</h3>
<p>В материалах проекта для Table 14 указаны California RMSE <b>0.4176 ± 0.0028</b> и Higgs accuracy <b>0.7317 ± 0.0010</b> для 64 кандидатов и 10 evaluation seed. Наши значения находятся рядом с ними, но это <b>не доказательство точного воспроизведения</b>: предобработка не подтверждена полностью, число повторов и среда отличаются. В рамках данного ревью статья заново не переаудировалась; эти справочные значения взяты из проверяемых материалов проекта.</p>
<p class="sources">Источники: {src('results/archives/tabpack-t4-complete.zip')}, {src('results/archives/higgs-t4-results.zip')}, {src('docs/HIGGS_RESULTS.md')}, {src('scripts/run_higgs.py',60)}. Точные строки таблиц и пути внутри ZIP сохранены в <a href="analysis.json">analysis.json</a>.</p></section>

<section><h2>4. Результаты архитектурного расширения</h2>
<p>Полный California split, но всего <b>два исходных кандидата</b>, собственная реализация и Apple MPS. Отбор может включать несколько checkpoints одной базовой модели, поэтому конечное число членов ансамбля может превышать два. Одни исходные HP и seed внутри пары позволяют исследовать замену архитектуры вместе с её последствиями для обучения и отбора; конечные ансамбли не фиксированы.</p>
{table(['Вариант','Test RMSE, mean ± SD','Средняя Δ к ReLU 384','Пар лучше ReLU 384'],arch_rows)}
{image('03_architecture.png','Каждая точка — разница test RMSE в одной полной паре main seed. Серые отрезки показывают диапазон трёх наблюдений, не доверительный интервал. Базовый вариант — ReLU ширины 384.')}
<p><b>Активации.</b> ReLU лучше GELU и SiLU во всех трёх парах. Средний проигрыш GELU — 0.013872 RMSE, SiLU — 0.016656. При этом параметры оптимизации не подбирались отдельно для каждой активации. Результат относится к данной общей процедуре и бюджету; утверждение «ReLU в целом лучше» не обосновано.</p>
<p><b>Ширина.</b> 256 дала меньшую RMSE во всех трёх парах, средняя разница −0.002896. Это небольшой последовательный сигнал в этом пилоте. У ширины 512 средняя разница −0.000695, но направление эффекта меняется между seed. Трёх запусков недостаточно для вывода об оптимальной ширине.</p>
<p><b>Одна большая MLP.</b> В двух парах она лучше ансамбля, в одной хуже; средняя разница −0.002358. Размер подбирался под <em>конечный логический</em> размер выбранного ReLU-ансамбля, отдельно для seed. Глубина 3, dropout 0.1 и размер embedding 32 фиксированы; две настройки оптимизатора обучались и выбирались по validation.</p>
{table(['Main seed','Параметров ReLU-ансамбля','Параметров одной MLP','Разница'],[[0,'743 763','744 097','+0.0449%'],[1,'190 005','189 751','−0.1337%'],[2,'942 020','942 001','−0.0020%']])}
<p>Это проверка сопоставимого числа параметров конечного предиктора, а не одинакового бюджета всего обучения. Среднее зарегистрированное время: ReLU 384 — <b>144.2 с</b>, ReLU 256 — <b>143.2 с</b>, ReLU 512 — <b>142.7 с</b>, одна MLP — <b>236.8 с за обе пробные настройки</b>. Физическое выделение из-за padding может отличаться от логического числа параметров. Замеры MPS выполнялись в разных job без контролируемого изолированного benchmark; пик GPU-памяти не измерен. Поэтому равенство параметров не означает равенства времени или памяти.</p>
<p class="note">Архитектурные показатели нельзя напрямую сопоставлять с основной T4-серией как тест двух реализаций: одновременно отличаются число кандидатов, протокол, реализация и устройство. Test уже использовался при просмотре нескольких вариантов, поэтому это исследовательский пилот.</p>
<p class="sources">Источники: {src('docs/ARCHITECTURE_RESULTS.md')}, {src('scripts/run_architecture_study.py',172)}, {src('scripts/run_architecture_study.py',223)}; исходные численные строки результатов перечислены в <a href="analysis.json">машинной сводке</a>, сопоставление параметров записано в matching.json соответствующего запуска.</p></section>

<section id="review"><h2>5. Содержательное ревью</h2>
<p>Приоритеты здесь относятся к надёжности исследовательских выводов: <b>P1</b> ограничивает сильное утверждение или точное воспроизведение; <b>P2</b> требует явного ограничения при интерпретации; <b>P3</b> — локальная проверка или синхронизация материалов. Наличие ограничения не означает, что сохранённая метрика неверна.</p>
{table(['Приоритет и замечание','Доказательство','Влияние и корректное действие'],[
['P1 · Точный runner California не сохранён локально', 'В config.json шести multi-seed ячеек указан scripts/run_multiseed.py и SHA-256 3d45f9…; самого файла нет в ZIP, локальных snapshots и ноутбуках проекта. В California ZIP также нет весов предикторов и complete.json.', 'Метрики проверяемы, но точный запуск и готовый predictor по этому комплекту восстановить нельзя. Нужен исходник с указанным hash и, если доступны, веса из исходной среды. Отсутствующее не объявлять сохранённым.'],
['P1 · Мало независимых отборов', src('docs/HIGGS_RESULTS.md',3) + '; California ZIP: два полных парных main seed; Higgs: один на размер.', 'Не интерпретировать три retraining как три полных отбора и SD как доверительный интервал. Выводы остаются описательными; дополнительные отборы — отдельный последующий блок.'],
['P2 · Собственная реализация не полностью совпадает с авторской', src('tests/test_reference_parity.py',156) + '; ' + src('docs/EXPERIMENT_LOG.md',94), 'Разный tie-breaking и CPU BF16-разница до 8.85e-6 за три шага. Влияние на завершённые архитектурные прогоны неизвестно; полный training parity не установлен. Не переносить результаты пилота непосредственно на оригинальный TabPack.'],
['P2 · Одна MLP сопоставлена по конечным параметрам', src('scripts/run_architecture_study.py',239) + '; matching.json; время суммируется на строке 272.', 'Честное сравнение конкретных процедур при сопоставимом размере предиктора, но не доказательство эффективности при равных FLOPs, времени, памяти или бюджете настройки.'],
['P2 · Время и память имеют разные границы', src('scripts/run_higgs.py',60) + '; ' + src('scripts/run_architecture_study.py',137), 'T4: train only; архитектуры: train + создание predictor. MPS использует CPU fallback; пика памяти нет. Сравнивать внутри однородной серии, показывать main/retraining раздельно.'],
['P2 · Сравнение со статьёй ограничено протоколом', src('src/higgs_experiment.py',38) + '; ' + src('docs/HIGGS_RESULTS.md',13), 'Train-only предобработка корректно изолирована, но точное совпадение с авторами не доказано. Близость чисел — справочное сопоставление.'],
['P2 · Test многократно просмотрен в расширении', src('docs/ARCHITECTURE_RESULTS.md',21) + '; ' + src('scripts/run_architecture_study.py',199), 'Не найдено передачи test в train/selection; однако дальнейшие решения после просмотра test делают исследование разведочным. Не выдавать эту оценку за независимый нетронутый финальный test.'],
['P3 · Документация и PDF не полностью синхронны', src('docs/CALIFORNIA_RESULTS.md',24) + ' упоминает seed 10, но не seed 20 в этом абзаце; полная T4-таблица отсутствует. ' + src('README.md',129) + ' помечает PDF как прежний снимок.', 'Для чтения использовать полную таблицу этого отчёта и актуальную редактируемую презентацию. Старый PDF не считать актуальным статусом.'],
['P3 · Проверка вероятностей в runner неполная', src('scripts/run_higgs.py',180) + ' проверяет форму и конечность, но не сумму и диапазон.', 'В фактических девяти массивах вероятности корректны: диапазон [0,1], максимальная ошибка суммы 2.38e-7. Для будущих запусков полезна проверка нормировки с float32-допуском.']])}
<h3>Что означает исправление log loss</h3>
<p>Три из девяти локально пересчитанных значений отличаются от записанных ровно на <b>5.960464477539063 × 10⁻⁸</b> — масштаб одного шага float32 около этих значений. Прежний допуск 1e-12 отклонял такие записи. В текущем runner допуск 1e-7 применяется только к float32; accuracy и исходные результаты не менялись. Точный механизм платформенной разницы не установлен. Это исправление проверки целостности результата, не улучшение качества модели.</p>
<p>Изменение файла runner меняет source hash и fingerprint будущего запуска. Исторический результат относится к старой версии; текущая команда не должна выдавать новый fingerprint за продолжение прежнего запуска.</p>
<h3>Оценка качества проделанной работы</h3>
<p><b>Сильная сторона</b> — теперь выводы опираются на сохранённые массивы предсказаний, а не только на выписанные числа. Положительно оцениваю раздельные seed отбора и повторного обучения, train-only предобработку, проверку hashes и сохранение среды.</p>
<p><b>Слабая сторона</b> — сохранность и упаковка выполнялись после обучения: в локальный California-комплект не вошли веса и точный multi-seed runner, а текстовый лог первого activation job не сохранён. Поэтому прежняя формулировка «блок полностью закрыт» была слишком широкой: выполненные опыты и проверка метрик завершены, но полная воспроизводимость каждого запуска не подтверждена.</p></section>

<section><h2>6. На какие гипотезы получен ответ</h2>
{table(['Гипотеза','Наблюдение','Вердикт этого блока'],[
['Больше исходных моделей улучшает ансамбль','California: 64 лучше 32 лучше 16 в двух отборах; Higgs: то же направление в одном отборе на размер','Поддержана в выполненных сравнениях; цена — рост времени и памяти. Универсальность не установлена.'],
['GELU или SiLU улучшит базовые MLP и ансамбль','Обе активации хуже ReLU в трёх парных пилотных запусках','В этом пилоте улучшения не получено. Не исключает эффекта после отдельной настройки или при большем N.'],
['Изменение ширины улучшит ансамбль','256 лучше 384 во всех трёх парах; 512 даёт смешанный эффект','Для 256 есть небольшой последовательный сигнал; оптимальная ширина не определена.'],
['Одна большая сеть заменит ансамбль при том же числе параметров','Одна MLP лучше в двух парах и хуже в одной; средняя RMSE чуть ниже','Однозначного преимущества и эквивалентности нет. Размеры предикторов сопоставлены, вычислительные бюджеты — нет.']])}
<p>Текущий блок дал завершённый набор измерений и ограниченные, проверяемые ответы. Он не устанавливает оптимальный размер ансамбля, общую лучшую активацию или ширину и не подтверждает полное совпадение собственного обучения с авторским. Новые гипотезы и дополнительные экспериментальные серии в это ревью не добавлялись.</p></section>

<section id="evidence"><h2>7. Доказательства, артефакты и повторение анализа</h2>
{table(['Комплект','Что проверено','Что не подтверждено'],[
['California T4 ZIP, 1 039 173 байта','SHA-256, CRC, 21 prediction/metric, исходные test labels, 7 selection hashes, 7 summaries; fingerprints отдельно сверены агентом','Веса, completion manifests и точный run_multiseed.py отсутствуют'],
['Higgs T4 ZIP, 121 719 441 байт','SHA-256, CRC, 15 completion manifests, 9 prediction/accuracy, test labels, нормировка probabilities, 3 summaries; привязки selection и fingerprints отдельно проверены','Точное совпадение предобработки со статьёй и полная переносимость обучения'],
['Локальные архитектуры','21 prediction-файл, включая 3 повторных ReLU; 18 уникальных variant × seed; 27 манифестов этапов; сверка с исходными labels','Пик MPS GPU-памяти, изолированный benchmark скорости, полный parity; текстовый лог первого activation job']])}
<p>SHA-256 California: <code class="hash">{D['verification']['california']['sha256']}</code><br>SHA-256 Higgs: <code class="hash">{D['verification']['higgs']['sha256']}</code></p>
<p><b>Повторить только анализ:</b> из корня проекта, в окружении с NumPy и Matplotlib:</p><pre>python reports/block_review_20261116/build_review.py
python reports/block_review_20261116/render_report.py</pre>
<p>Скрипты читают фиксированные сохранённые результаты и создают только файлы отчёта. Обучение, подбор параметров, изменения исходных результатов и отправка в удалённый репозиторий не выполняются. HTML содержит изображения внутри себя и открывается без сети. Полные точные численные строки — в <a href="analysis.json">analysis.json</a>.</p>
<p>Основные материалы: {src('README.md')}, {src('docs/EXPERIMENT_LOG.md')}, {src('docs/CALIFORNIA_RESULTS.md')}, {src('docs/HIGGS_RESULTS.md')}, {src('docs/ARCHITECTURE_RESULTS.md')}.</p>
<p><a href="https://chatgpt.com/space/page_67cd5b8859b8819185fc143e3c49946e">Актуальная редактируемая презентация</a> · <a href="../../presentation/TabPack_checkpoint_en.pdf">Прежний PDF-снимок</a></p>
</section><footer>Ревью текущего экспериментального блока · 16 ноября 2026 · Отчёт не является финальной сдачей по предмету</footer>
'''

CSS = '''
:root{--ink:#17344b;--muted:#516579;--blue:#205b94;--line:#d8e2eb;--paper:#fff;--bg:#eef3f7}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1180px;margin:30px auto;background:var(--paper);padding:55px 64px;box-shadow:0 8px 35px #17344b12}header{border-bottom:3px solid var(--blue);padding-bottom:28px}
h1{font-size:42px;line-height:1.17;letter-spacing:-1px;margin:14px 0 22px}h2{font-size:27px;line-height:1.3;margin:0 0 20px}h3{font-size:20px;margin:30px 0 12px}p{margin:12px 0}section{padding:35px 0;border-bottom:1px solid var(--line)}
.eyebrow{font-size:12px;letter-spacing:1.5px;color:var(--blue);font-weight:750}.lead{font-size:20px;line-height:1.5}.meta,figcaption,.sources,footer{font-size:13px;color:var(--muted)}.summary{background:#f7fafc;margin:28px -24px 0;padding:28px 24px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:25px}.cards>div{border-top:2px solid var(--blue);padding-top:13px}.cards b{display:block;font-size:16px}.cards p{font-size:14px}.number{display:block;font-size:35px;font-weight:750;line-height:1.3;color:var(--blue);margin-bottom:8px}
nav{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;padding:23px 0}a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:3px}.source{overflow-wrap:anywhere}figure{margin:25px 0}figure img{display:block;width:100%;height:auto;border:1px solid #edf0f4}figcaption{margin-top:9px;line-height:1.5}.diagram{background:#f9fbfd;border:1px solid var(--line);padding:12px}.diagram svg{width:100%;height:auto}
.table{overflow-x:auto;margin:18px 0 22px}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.5}th,td{padding:12px 13px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}th{background:#edf3f8;font-weight:700}tr:nth-child(even) td{background:#fafcfd}td:first-child{font-weight:550}code{font:13px/1.5 ui-monospace,SFMono-Regular,monospace;background:#eef3f7;padding:2px 4px;border-radius:3px}.hash{overflow-wrap:anywhere}pre{padding:16px;background:#eef3f7;overflow:auto;font-size:13px;line-height:1.7}.note{border-left:3px solid #d4842d;background:#fff8ed;padding:15px 18px}footer{padding-top:30px}
@media(max-width:800px){main{padding:25px 18px;margin:0}.cards{grid-template-columns:1fr;gap:14px}h1{font-size:32px}.summary{margin-left:0;margin-right:0;padding:20px}h2{font-size:24px}th,td{padding:10px}table{min-width:640px}.lead{font-size:18px}}
@media print{body{background:white;font-size:11pt}main{padding:0;box-shadow:none;max-width:none;margin:0}nav{display:none}h1{font-size:28pt}h2{font-size:18pt}section{padding:22px 0}table{font-size:9pt}figure,.cards,tr{break-inside:avoid}thead{display:table-header-group}a{color:inherit}header{break-after:avoid}.summary{margin:20px 0}pre{white-space:pre-wrap}.table{overflow:visible}}
'''
(OUT/'report.html').write_text('<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TabPack — ревью экспериментального блока</title><style>'+CSS+'</style></head><body><main>'+body+'</main></body></html>')
print(OUT/'report.html')
