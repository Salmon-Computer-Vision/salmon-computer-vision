"""Run with: python -m pytest tests/test_error_visualization.py -q"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from object_detection.tracking_eval.error_analysis import (
    analyze, atomic_directory, bbox, classify_frame, iou_matrix, main as analyze_main)
from object_detection.tracking_eval.error_gallery import (
    event_frames, sample_errors, select_videos, directional_counts, main as render_main)
from object_detection.tracking_eval.count_metrics import CountSettings, count_track_events
from object_detection.tracking_eval.eval_common import write_csv


def row(tid=1, cls=0, x=10, y=10, f=0, w=20, h=10):
    return dict(track_id=tid, class_id=cls, x_px=x, y_px=y, width_px=w, height_px=h,
                frame_idx=f, mot_frame=f+1, confidence=.9, rotation_deg=0)


def test_categories_and_one_to_one():
    gt = [row(), row(tid=2,x=70)]
    pr = [row(tid=10,cls=1), row(tid=11), row(tid=12,x=42), row(tid=13,x=84)]
    results, missed = classify_frame(pr, gt, 120,100)
    assert Counter(r[1] for r in results) == Counter(species_confusion=1,duplicate_candidate=1,
                                                  background_candidate=1,localization_candidate=1)
    assert missed == [1]


def test_empty_frames():
    assert classify_frame([],[],100,100) == ([],[])
    assert classify_frame([],[row()],100,100)[1] == [0]
    assert classify_frame([row()],[],100,100)[0][0][1] == 'background_candidate'


def test_cardinality_before_iou(monkeypatch):
    import object_detection.tracking_eval.error_analysis as module
    monkeypatch.setattr(module,'iou_matrix',lambda a,b: np.array([[.99,.51],[.51,.49]]))
    results, missed = classify_frame([row(),row(tid=2)],[row(),row(tid=2)],100,100)
    assert not missed
    assert [r[2] for r in results] == [1,0]


def test_rotated_clipped_geometry():
    r = row(x=5,y=0,w=20,h=10)
    r['rotation_deg']=90
    assert bbox(r,100,100,True) == pytest.approx((0,0,5,20))
    assert iou_matrix([(0,0,10,10)],[(0,0,10,10)])[0,0] == 1


def test_sampling_deterministic_and_capped():
    errors = [dict(source='pred',video_stem=f'v{v}',track_id=str(t),category='background_candidate',
                   episode='1',frame_idx=str(f),class_id='0',site=str(v%2),confidence=str(.3+t/100))
              for v in range(5) for t in range(5) for f in range(10)]
    a = sample_errors(errors,9,2,42)
    assert a == sample_errors(list(reversed(errors)),9,2,42)
    for mode in ['random','high_confidence']:
        rows=[r for r in a if r['sampling_mode']==mode]
        assert len(rows)==9
        assert max(Counter(r['video_stem'] for r in rows).values())<=2
        assert len({(r['video_stem'],r['track_id']) for r in rows})==9


def test_rank_cancellation_and_no_overcounts():
    ranking=[dict(video_stem='net',signed_error=3,group_excess=3),
             dict(video_stem='cancel',signed_error=0,group_excess=8),
             dict(video_stem='under',signed_error=-1,group_excess=0)]
    assert set(select_videos(ranking,1,1))=={'net','cancel'}
    assert not select_videos(ranking[2:],3,3)


def test_event_crossing_frames_and_roi():
    rows=[row(x=x,f=i) for i,x in enumerate([0,20,45,70])]
    ev=count_track_events(rows,frame_width=100,frame_height=100,settings=CountSettings(),ground_truth=False)[0]
    assert event_frames(ev,rows,100,100,CountSettings()) == [0,1,2,3]
    assert not event_frames(ev,rows,100,100,CountSettings(drop_bounding_boxes=True,bound_line_ratio=0))


def test_atomic_report_keeps_old_on_failure(tmp_path):
    dest=tmp_path/'report'
    atomic_directory(dest,lambda d:(d/'old').write_text('keep'))
    def fail(d):
        (d/'new').write_text('partial')
        raise ValueError('failed')
    with pytest.raises(ValueError): atomic_directory(dest,fail)
    assert (dest/'old').read_text()=='keep'
    assert not (dest/'new').exists()
    unowned=tmp_path/'unowned';unowned.mkdir()
    with pytest.raises(ValueError): atomic_directory(unowned,lambda d:None)


def synthetic_dataset(root):
    import cv2
    import pyarrow as pa
    import pyarrow.parquet as pq
    root.mkdir(parents=True,exist_ok=True)
    seqs=[];status=[];coverage=[];pred=[];gt=[];events=[]
    for stem in ['fish','negative','excluded']:
        path=root/f'{stem}.mp4'
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(960,540))
        assert writer.isOpened()
        pr=[];gr=[]
        for f in range(12):
            x=240+f*36
            frame=np.full((540,960,3),45,np.uint8)
            cv2.rectangle(frame,(int(x),120),(int(x+120),180),(130,190,160),-1)
            cv2.putText(frame,'SYNTHETIC TEST CLIP',(20,510),cv2.FONT_HERSHEY_SIMPLEX,1,(230,230,230),2)
            writer.write(frame)
            if stem=='fish':
                gr += [row(tid=1,x=x,y=120,w=120,h=60,f=f),row(tid=2,x=50,y=250,w=60,h=30,f=f)]
                pr += [row(tid=10,cls=1,x=x,y=120,w=120,h=60,f=f),
                       row(tid=11,x=x+4,y=120,w=120,h=60,f=f),
                       row(tid=12,x=x,y=370,w=80,h=40,f=f)]
            else:
                pr += [row(tid=5,x=x,y=350,w=80,h=40,f=f)]
        writer.release()
        for rows in (pr,gr):
            for r in rows:r.update(split='val',video_stem=stem)
        pred+=pr;gt+=gr
        seqs.append(dict(split='val',video_stem=stem,site='demo',width=960,height=540,
            nb_frames=12,n_gt_rows=len(gr),status='ok' if gr else 'condition_negative',fps=10,local_video_path=str(path.resolve())))
        status.append(dict(split='val',video_stem=stem,status='ok',eligible_for_evaluation='true',
            frames_decoded=12,predictions_written=len(pr)))
        coverage.append(dict(video_stem=stem,fully_annotated=str(stem!='excluded').lower()))
        if stem!='excluded':
            for source,rows in [('gt',gr),('pred',pr)]:
                for e in count_track_events(rows,frame_width=960,frame_height=540,settings=CountSettings(),ground_truth=source=='gt'):
                    events.append(dict(video_stem=stem,source=source,class_name=['Coho','Sockeye'][e['class_id']],**e))
    for filename,rows in [('seq.csv',seqs),('status.csv',status),('coverage.csv',coverage),('gt.csv',gt),('events.csv',events)]:
        write_csv(root/filename,rows,list(rows[0]))
    pq.write_table(pa.Table.from_pylist(pred),root/'pred.parquet')
    (root/'classes.yaml').write_text('names: [Coho, Sockeye]\n')
    (root/'counts.json').write_text(json.dumps(dict(split='val',annotation_scope='verified',
        settings=vars(CountSettings()),gt_events=1,pred_events=4)))
    common=['--gt-csv',str(root/'gt.csv'),'--sequences-csv',str(root/'seq.csv'),
        '--inference-status-csv',str(root/'status.csv'),'--predictions-parquet',str(root/'pred.parquet'),
        '--data-yaml',str(root/'classes.yaml'),'--coverage-csv',str(root/'coverage.csv'),'--split','val']
    return common


@pytest.mark.skipif(not shutil.which('ffmpeg'),reason='FFmpeg required')
def test_end_to_end(tmp_path):
    common=synthetic_dataset(tmp_path)
    analysis=tmp_path/'analysis';gallery=tmp_path/'gallery'
    analyze_main(common+['--count-events',str(tmp_path/'events.csv'),'--count-summary',str(tmp_path/'counts.json'),'--output-dir',str(analysis)])
    summary=json.loads((analysis/'summary.json').read_text())
    assert summary['sequences']==2
    assert summary['counts']['background_candidate']==24
    assert summary['counts']['duplicate_candidate']==12
    assert summary['counts']['species_confusion']==12
    assert summary['counts']['missed_gt']==12
    render_main(common+['--analysis-dir',str(analysis),'--output-dir',str(gallery),'--video-max-width','960'])
    manifest=json.loads((gallery/'gallery.json').read_text())
    assert len(manifest['selected_videos'])==2
    assert len(manifest['storyboards'])==5
    assert Counter(e['source'] for e in manifest['storyboards']) == {'gt':1, 'pred':4}
    gt_story = next(e for e in manifest['storyboards'] if e['source']=='gt')
    assert gt_story['track_id']=='1'
    assert gt_story['frames'][0]==0 and gt_story['frames'][-1]==11
    from PIL import Image
    with Image.open(gallery/f"event_frames/{gt_story['key']}_0.jpg") as im:
        assert min(im.getpixel((242,238))) > 200  # thick white GT highlight
    page=(gallery/'index.html').read_text()
    assert 'Ground-truth count events' in page
    assert 'Predicted count-event candidates' in page
    assert 'GT ID 1' in page
    assert 'Showing 0 of 0 events.' in page  # genuine negative sequence
    fish_total=next(r for r in manifest['directional_counts'] if r['video_stem']=='fish' and r['class_name']=='All species')
    assert fish_total['gt_right']==1 and fish_total['pred_right']==3
    assert (gallery/'directional_counts.csv').is_file()
    assert (gallery/'index.html').is_file()
    for v in manifest['selected_videos']:
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(gallery/v['video_path'])]))
        stream=probe['streams'][0]
        assert stream['codec_name']=='h264'
        assert int(stream['nb_frames'])==12
        assert stream['height']==656
    # Missing raw video must not replace an existing valid gallery.
    report_before = (gallery/'index.html').read_bytes()
    (tmp_path/'fish.mp4').rename(tmp_path/'fish.removed')
    with pytest.raises(FileNotFoundError, match='Materialized video missing'):
        render_main(common+['--analysis-dir',str(analysis),'--output-dir',str(gallery)])
    assert (gallery/'index.html').read_bytes() == report_before
    # Stale event inputs must fail before publishing a new analysis report.
    old=(analysis/'summary.json').read_bytes()
    (tmp_path/'events.csv').write_text((tmp_path/'events.csv').read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError,match='Count events disagree'):
        analyze_main(common+['--count-events',str(tmp_path/'events.csv'),'--count-summary',str(tmp_path/'counts.json'),'--output-dir',str(analysis)])
    assert (analysis/'summary.json').read_bytes()==old


def test_yaml_stage_dependencies():
    import yaml
    root=Path(__file__).resolve().parents[1]
    pipeline=yaml.safe_load((root/'dvc.yaml').read_text())
    params=yaml.safe_load((root/'params.yaml').read_text())
    for stage in ['analyze_tracking_errors','render_tracking_error_gallery']:
        assert pipeline['stages'][stage]['foreach']==['val','test']
    assert params['error_gallery']['samples_per_species']==25


def test_no_prediction_errors_produces_valid_empty_gallery(tmp_path):
    import pyarrow.parquet as pq
    common=synthetic_dataset(tmp_path)
    path=tmp_path/'pred.parquet'
    pq.write_table(pq.read_table(path).slice(0,0),path)
    with (tmp_path/'status.csv').open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:r['predictions_written']=0
    write_csv(tmp_path/'status.csv',rows,list(rows[0]))
    with (tmp_path/'events.csv').open() as f:
        reader=csv.DictReader(f);fields=reader.fieldnames
        events=[r for r in reader if r['source']=='gt']
    write_csv(tmp_path/'events.csv',events,fields)
    summary=json.loads((tmp_path/'counts.json').read_text());summary['pred_events']=0
    (tmp_path/'counts.json').write_text(json.dumps(summary))
    analysis=tmp_path/'analysis';gallery=tmp_path/'gallery'
    analyze_main(common+['--count-events',str(tmp_path/'events.csv'),'--count-summary',str(tmp_path/'counts.json'),'--output-dir',str(analysis)])
    # No crops/videos needed: missing source videos are harmless in this case.
    for video in tmp_path.glob('*.mp4'):video.unlink()
    render_main(common+['--analysis-dir',str(analysis),'--output-dir',str(gallery)])
    assert 'No predicted error candidates' in (gallery/'index.html').read_text()
    assert json.loads((gallery/'gallery.json').read_text())['selected_videos']==[]


def test_directional_totals_distinguish_gross_and_net():
    events=[dict(video_stem='turn',source=s,class_name='Sockeye',direction=d)
            for s,d,n in [('gt','r',1),('gt','l',1),('pred','r',4),('pred','l',3)]
            for _ in range(n)]
    total=next(r for r in directional_counts(events) if r['class_name']=='All species')
    assert total['gt_total']==2 and total['pred_total']==7
    assert total['total_error']==5 and total['net_flow_error']==1
    assert directional_counts([])==[]


def test_gt_rotated_crossing_uses_gt_center():
    rows=[row(x=x,f=i,w=20,h=10) for i,x in enumerate([20,35,45,55,65])]
    for r in rows:r['rotation_deg']=90
    event=dict(track_id=1,start_frame=0,end_frame=4,direction='r')
    assert event_frames(event,rows,100,100,CountSettings(),ground_truth=True)==[0,2,3,4]
    assert event_frames(event,rows,100,100,CountSettings(),ground_truth=False)==[0,1,2,4]


def test_storyboard_caps_independent_per_source(tmp_path):
    common=synthetic_dataset(tmp_path)
    analysis=tmp_path/'analysis';gallery=tmp_path/'gallery'
    analyze_main(common+['--count-events',str(tmp_path/'events.csv'),'--count-summary',str(tmp_path/'counts.json'),'--output-dir',str(analysis)])
    render_main(common+['--analysis-dir',str(analysis),'--output-dir',str(gallery),'--max-events-per-video','1'])
    result=json.loads((gallery/'gallery.json').read_text())
    fish=next(v for v in result['selected_videos'] if v['video_stem']=='fish')
    assert fish['gt_storyboards_shown']==1 and fish['gt_storyboards_total']==1
    assert fish['pred_storyboards_shown']==1 and fish['pred_storyboards_total']==3
    assert Counter(e['source'] for e in result['storyboards'] if e['video_stem']=='fish')=={'gt':1,'pred':1}
    assert 'Showing 1 of 3 events.' in (gallery/'index.html').read_text()


def test_gt_return_detection_and_endpoints():
    from object_detection.tracking_eval.error_gallery import gt_return_candidates
    names={0:'Coho'}
    rows=[row(x=x,f=i) for i,x in enumerate([10,20,50,60,50,20,10])]
    result=gt_return_candidates(rows,100,100,CountSettings(),names)
    assert len(result)==1
    c=result[0]
    assert c['direction']=='r_then_l' and c['crossing_count']==2
    assert c['net_contribution']==0 and c['counted'] is False
    assert c['frames']==[0,1,2,4,5,6]
    assert count_track_events(rows,frame_width=100,frame_height=100,settings=CountSettings(),ground_truth=True)==[]
    reverse=[row(x=x,f=i) for i,x in enumerate([70,50,10,50,70])]
    assert gt_return_candidates(reverse,100,100,CountSettings(),names)[0]['direction']=='l_then_r'


def test_gt_return_excludes_touches_gaps_and_counted_segments():
    from object_detection.tracking_eval.error_gallery import gt_return_candidates
    def candidates(xs,frames=None,settings=CountSettings()):
        rows=[row(x=x,f=i if frames is None else frames[i]) for i,x in enumerate(xs)]
        return gt_return_candidates(rows,100,100,settings,{0:'Coho'})
    assert not candidates([10,40,10])  # center only touches line
    assert not candidates([10,60,10],frames=[0,20,40])  # expired segments
    assert not candidates([10,60,10,60])  # ends on opposite side; actual count event
    assert not candidates([10,60,10],settings=CountSettings(drop_bounding_boxes=True,bound_line_ratio=.1))
    # Equality at a segment endpoint is deliberately excluded from strict-side returns.
    assert not candidates([40,60,10,40])
    # The exact gap boundary is retained: ten missed frames do not finalize a segment.
    assert candidates([10,60,10],frames=[0,11,22])


def test_gt_return_uses_rotated_center_and_keeps_all_crossings():
    from object_detection.tracking_eval.error_gallery import gt_return_candidates
    # Rotated center x=x-5; unrotated center x=x+10 would stay on the right throughout.
    rows=[row(x=x,f=i) for i,x in enumerate([45,65,45,65,45])]
    for r in rows:r['rotation_deg']=90
    c=gt_return_candidates(rows,100,100,CountSettings(),{0:'Coho'})[0]
    assert c['crossing_count']==4 and len(c['crossings'])==4
    assert c['crossings_shown']==2 and len(c['frames'])<=6


def test_net_summary_cancels_only_within_video_species():
    from object_detection.tracking_eval.error_gallery import net_error_summary
    events=[dict(video_stem='a',class_name='Coho',source='gt',direction='r'),
            dict(video_stem='a',class_name='Coho',source='gt',direction='l'),
            dict(video_stem='a',class_name='Coho',source='pred',direction='r'),
            dict(video_stem='a',class_name='Coho',source='pred',direction='l')]
    m=net_error_summary(directional_counts(events),2)
    assert m['absolute_net_error_sum_species']==0 and m['nMAE_net_species_gt_total_normalized']==0
    events += [dict(video_stem='b',class_name='Coho',source='pred',direction='r'),
               dict(video_stem='b',class_name='Sockeye',source='pred',direction='l')]
    m=net_error_summary(directional_counts(events),2)
    assert m['absolute_net_error_sum_species']==2
    assert m['MAE_net_species_sum_per_video']==1 and m['nMAE_net_species_gt_total_normalized']==1
    assert net_error_summary([],2)['nMAE_net_species_gt_total_normalized'] is None


def synthetic_return_dataset(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import cv2
    common=synthetic_dataset(root)
    with (root/'seq.csv').open() as f:seqs=list(csv.DictReader(f))
    for r in seqs:
        if r['video_stem']=='negative':r.update(n_gt_rows=12,status='ok')
    write_csv(root/'seq.csv',seqs,list(seqs[0]))
    with (root/'gt.csv').open() as f:gt=list(csv.DictReader(f))
    xs=[240,280,320,360,420,500,550,500,420,360,300,240]
    for i,x in enumerate(xs):
        gt.append(dict(row(tid=1,x=x,y=350,w=80,h=40,f=i),split='val',video_stem='negative'))
    write_csv(root/'gt.csv',gt,list(gt[0]))
    path=root/'pred.parquet'
    table=pq.read_table(path)
    pq.write_table(pa.Table.from_pylist([r for r in table.to_pylist() if r['video_stem']!='negative'],schema=table.schema),path)
    with (root/'status.csv').open() as f:status=list(csv.DictReader(f))
    for r in status:
        if r['video_stem']=='negative':r['predictions_written']=0
    write_csv(root/'status.csv',status,list(status[0]))
    with (root/'events.csv').open() as f:events=list(csv.DictReader(f))
    events=[e for e in events if e['video_stem']!='negative']
    write_csv(root/'events.csv',events,list(events[0]))
    counts=json.loads((root/'counts.json').read_text());counts['pred_events']=3
    (root/'counts.json').write_text(json.dumps(counts))
    writer=cv2.VideoWriter(str(root/'negative.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(960,540))
    assert writer.isOpened()
    for x in xs:
        frame=np.full((540,960,3),45,np.uint8)
        cv2.rectangle(frame,(x,350),(x+80,390),(130,190,160),-1)
        cv2.putText(frame,'SYNTHETIC RETURN TRACK',(20,510),cv2.FONT_HERSHEY_SIMPLEX,1,(230,230,230),2)
        writer.write(frame)
    writer.release()
    return common


def test_return_only_video_is_rendered_without_adding_counts(tmp_path):
    common=synthetic_return_dataset(tmp_path)
    analysis=tmp_path/'analysis';gallery=tmp_path/'gallery'
    analyze_main(common+['--count-events',str(tmp_path/'events.csv'),'--count-summary',str(tmp_path/'counts.json'),'--output-dir',str(analysis)])
    before=(analysis/'count_events.csv').read_bytes()
    render_main(common+['--analysis-dir',str(analysis),'--output-dir',str(gallery)])
    result=json.loads((gallery/'gallery.json').read_text())
    v=next(v for v in result['selected_videos'] if v['video_stem']=='negative')
    assert v['reasons']==['gt_cross_and_return']
    assert v['gt_count']=='0' and v['pred_count']=='0'
    assert v['gt_return_total']==1 and v['gt_storyboards_total']==0
    c=next(e for e in result['storyboards'] if e['kind']=='gt_return')
    assert c['frames']==[0,4,5,7,8,11]
    assert (gallery/c['image_path']).is_file()
    assert len(json.loads((gallery/'gt_return_candidates.json').read_text())['candidates'])==1
    assert (analysis/'count_events.csv').read_bytes()==before
    page=(gallery/'index.html').read_text()
    assert 'GT RETURN ID 1' in page and 'not counted' in page
    assert (gallery/'net_count_metrics.json').is_file()
