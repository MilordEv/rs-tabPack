#!/usr/bin/env python3
"""Persist observed Colab metrics; this is NOT local archive/model verification."""
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
# Values read from the completed notebook's evidence output on 5 December.
# Group fields: main seed, implementation, main seconds, retraining seconds,
# main peak allocated MiB, inference median seconds, conditional RMSE values.
GROUPS = [
 (0,'upstream',81.245553551,127.75238965199998,179.5068359375,.002197425999980851,[.4204533653038441,.41932631133273535,.42036662435882166]),
 (0,'own_relu',99.491408965,122.17037933699999,185.96826171875,.002902051000035044,[.4217359926815509,.4221029672087017,.4228995604433991]),
 (10,'upstream',112.28195133200006,168.821801479,179.3310546875,.002156021500127281,[.42360505000555604,.4196884204219515,.42246386438620437]),
 (10,'own_relu',133.83472177800002,219.74985036799978,186.6796875,.0027485895000154414,[.4208694391682957,.4184282793524997,.42454423622293436]),
 (20,'upstream',107.5729861010002,152.97147467299988,177.96240234375,.0018098180000833963,[.41964381087405156,.4187974804119686,.42085371946373606]),
 (20,'own_relu',119.28247639200004,129.76755131900018,183.38623046875,.0013480859998935557,[.42120135291504973,.42055418831160163,.4184323090870834]),
]
FINGERPRINTS = ['9606dfcfa92f2b7337f2d7b05528fabc367d8ee1d20783ba99a1cd25c837e65e',
 'c0fa4ecc878795dd6992fd88ed055067a8d3215b9906bc0a6733b363e3ec6f2c',
 'a7be7cf89e3927be11569d072a54a6c18cedd16e84aa02b0f2b058f1fef09456']


def main():
    groups, observations = [], []
    for seed, method, selection, retraining, memory, latency, scores in GROUPS:
        groups.append(dict(main_seed=seed,method=method,mean_rmse=statistics.mean(scores),
            conditional_sd=statistics.pstdev(scores),selection_seconds=selection,
            retraining_seconds=retraining,total_seconds=selection+retraining,
            peak_allocated_mib=memory,inference_batch_milliseconds=latency*1000))
        observations.extend(dict(main_seed=seed,method=method,eval_seed=seed+i,test_rmse=score)
                            for i,score in enumerate(scores,1))
    methods={}
    for method in ['upstream','own_relu']:
        rows=[r for r in groups if r['method']==method]
        scores=[r['mean_rmse'] for r in rows]
        methods[method]=dict(mean_rmse=statistics.mean(scores),sd_between_selection_means=statistics.pstdev(scores),
                            mean_total_seconds=statistics.mean(r['total_seconds'] for r in rows))
    assert abs(methods['upstream']['mean_rmse']-.4205776273954299)<1e-14
    assert abs(methods['own_relu']['mean_rmse']-.42119648059901293)<1e-14
    paired=[]
    for seed in [0,10,20]:
        rows={r['method']:r for r in groups if r['main_seed']==seed}
        paired.append(dict(main_seed=seed,rmse_gap=rows['own_relu']['mean_rmse']-rows['upstream']['mean_rmse'],
                           total_time_ratio=rows['own_relu']['total_seconds']/rows['upstream']['total_seconds']))
    result=dict(status='observed_gpu_verified_archive_transfer_pending',
        evidence_source='Transcribed from the rendered Colab evidence cell; local archive/model verification NOT performed.',
        notebook_url='https://colab.research.google.com/drive/1BkfQnJkzmB-Z5tAmRbq1AEGzdwdSxd5Y',
        archive_name='tabpack-full-comparison-20261205-verified.zip',archive_bytes=290796278,
        observed_archive_sha256='cfd793faebc9de76b54cdf7cbc354451f190f759289a4b822abaaf151b406c76',
        full_repeats_per_method=3,conditional_retrainings_per_repeat=3,total_training_stages=24,
        observed_gpu_verifications=[dict(main_seed=seed,status='passed',prediction_files_checked=6,
            maximum_prediction_difference=0.,fingerprint=fp) for seed,fp in zip([0,10,20],FINGERPRINTS)],
        methods=methods,groups=groups,paired=paired,observations=observations,
        statistical_equivalence_established=False)
    (ROOT/'observed_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for name,rows in [('per_selection.csv',groups),('per_seed.csv',observations)]:
        with (ROOT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for method,label,color,offset in [('upstream','Авторская','#205b94',-.08),('own_relu','Наша','#138a83',.08)]:
        for i,seed in enumerate([0,10,20]):
            row=next(r for r in groups if r['method']==method and r['main_seed']==seed)
            scores=[r['test_rmse'] for r in observations if r['method']==method and r['main_seed']==seed]
            axes[0].scatter([i+offset]*3,scores,color=color,alpha=.4,s=28)
            axes[0].scatter(i+offset,row['mean_rmse'],color=color,s=95,marker='_',linewidth=3,label=label if i==0 else None)
    axes[0].set(title='RMSE: точки — переобучения, черта — среднее',ylabel='Test RMSE ↓')
    axes[0].legend(frameon=False)
    axes[0].ticklabel_format(axis='y',style='plain',useOffset=False)
    axes[1].plot(range(3),[r['total_time_ratio'] for r in paired],'o-',color='#694fa0')
    axes[1].axhline(1,color='gray',linestyle='--')
    axes[1].set(title='Время: отбор + три переобучения',ylabel='Наша / авторская ↓')
    for ax in axes:
        ax.set_xticks(range(3),[0,10,20]);ax.set_xlabel('Seed полного отбора');ax.grid(axis='y',alpha=.2)
    fig.suptitle('California Housing · N=16 · 3 полных повтора на реализацию')
    fig.savefig(ROOT/'comparison.png',dpi=180);plt.close(fig)
    gap=methods['own_relu']['mean_rmse']-methods['upstream']['mean_rmse']
    lines=['# Три полных повтора сравнения TabPack — 5 декабря 2026','',
        '**Обучение и GPU-проверка наблюдались в Colab. Архив не перенесён и утрачен после завершения сессии; независимая локальная проверка этих весов невозможна.**',
        'Числа ниже сохранены из вывода завершённого Colab-ноутбука; это отчёт по наблюдаемым данным, не локальная проверка большого архива.','',
        'Для каждой реализации: 3 новых полных отбора (seed 0/10/20), по 3 переобучения после каждого (1–3/11–13/21–23). Итого 6 отборов + 18 переобучений = 24 этапа обучения. Все запуски выполнены на одной T4. Исторический запуск 29 ноября не добавлен как четвёртый повтор.','',
        '| Seed полного отбора | Авторская RMSE | Наша RMSE | Наша − авторская | Время: наша / авторская |',
        '|---|---:|---:|---:|---:|']
    for r in paired:
        by={x['method']:x for x in groups if x['main_seed']==r['main_seed']}
        lines.append(f"| {r['main_seed']} | {by['upstream']['mean_rmse']:.6f} | {by['own_relu']['mean_rmse']:.6f} | {r['rmse_gap']:+.6f} | {r['total_time_ratio']:.3f} |")
    lines+=['','Каждая RMSE в таблице — среднее трёх переобучений после соответствующего отбора.','',
        '| Реализация | Среднее RMSE ± SD между средними трёх отборов | Среднее время полного повтора, с |',
        '|---|---:|---:|']
    for method,label in [('upstream','Авторская'),('own_relu','Наша')]:
        r=methods[method];lines.append(f"| {label} | {r['mean_rmse']:.6f} ± {r['sd_between_selection_means']:.6f} | {r['mean_total_seconds']:.2f} |")
    lines+=['',f'Средний разрыв: **{gap:+.6f} RMSE ({gap/methods["upstream"]["mean_rmse"]*100:+.3f}%)**. Наша реализация лучше в 1/3 полных повторов; авторская — в 2/3. Разница зависит от первоначального отбора. Прежний вывод по одному отбору переоценивал устойчивость разрыва.','',
        '![Все 18 переобучений и стоимость](comparison.png)','',
        'SD рассчитан с ddof=0 между тремя средними отбора. Девять переобучений на реализацию не считаются девятью независимыми полными повторами. Три отбора не доказывают статистическую эквивалентность.','',
        'По выводу GPU-verifier все 18 predictors воспроизвели сохранённые прогнозы точно (максимальная разность 0); манифесты и метрики прошли проверку в Colab. Локально веса и прогнозы ещё не проверены.','',
        'Порядок реализаций чередовался (авторская/наша, наша/авторская, авторская/наша). Время включает отбор и три переобучения, журналирование и создание predictor; исключает предобработку и последующее сохранение моделей. Во время seed10 создавался резервный ZIP seed0, поэтому возможное влияние CPU/дисковой нагрузки не измерено. Время является описательной оценкой, а не чистым аппаратным benchmark.','',
        'Исторически наблюдаемый архив: `tabpack-full-comparison-20261205-verified.zip`, 290796278 байт; SHA-256: `cfd793faebc9de76b54cdf7cbc354451f190f759289a4b822abaaf151b406c76`. После отключения Colab повторное подключение показало пустую среду (`ARCHIVE_EXISTS: False`). Веса этой GPU-серии утрачены. Числа выше сохранены из вывода ноутбука. Локальная CPU-попытка остановлена до завершения первой эпохи из-за низкой скорости; завершённых этапов она не добавляет. Для повторного GPU-прогона сначала нужен проверенный перенос архива.','']
    (ROOT/'report.md').write_text('\n'.join(lines))
    print(json.dumps({'mean_gap':gap,'methods':methods,'paired':paired},indent=2))

if __name__=='__main__':main()
