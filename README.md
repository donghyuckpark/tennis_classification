테니스 스트로크 분류 실험 결과
Python 3.12.16, PyTorch 2.8.0+cpu, CPU, 시드 42.
검증 Macro-F1이 가장 높은 모델을 선택했다. 동점이면 학습 파라미터가 적은 모델을 우선했다.
동작	학습	검증	테스트
forehand	33	22	22
backhand	32	22	22
serve	33	21	22
선정 모델은 baseline이며 33번째 에포크의 가중치를 사용했다.
모델	평가	정답 수	정확도	Macro-F1
baseline	val	50/65	76.9%	0.7717
uniform	val	49/65	75.4%	0.7557
delta	val	48/65	73.8%	0.7475
gru	val	48/65	73.8%	0.7416
baseline	test	49/66	74.2%	0.7433
키포인트만으로 학습과 평가를 다시 실행하려면 설치 후 `python run_all.py --skip-demo`를 사용한다.
데모를 다시 만들 때는 별도로 테스트 원본 영상이 필요하다.
<!-- END:GENERATED-SUMMARY -->
실행 환경과 설치
이 저장소는 THETIS 실내 스윙 영상을 포핸드(0), 백핸드(1), 서브(2)로 분류한 실험이다. 영상별 3D 키포인트, 라벨이 포함된 경로, 네 모델의 가중치와 예측 기록을 제공한다. 원본과 데모 MP4는 포함하지 않는다.
Linux x86-64, Python 3.12.16, PyTorch 2.8.0+cpu로 실행했다. 64비트 Python 3.12 환경을 권장한다. 저장소 최상위 폴더에서 실행한다. Windows에서는 압축을 모두 푼 뒤 `RUN_ALL.bat`로 가상환경 생성, 설치 및 실험을 시작할 수도 있다. 첫 설치는 인터넷 연결이 필요하다.
```bash
python -m venv .venv
```
Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`, Windows 명령 프롬프트에서는 `.venv\Scripts\activate.bat`, Linux에서는 `source .venv/bin/activate`로 활성화한다.
```bash
python -m pip install -r requirements.txt
python run_all.py --skip-demo --skip-zip
```
Linux에서 CPU 전용 휠을 먼저 설치하려면 requirements 설치 전에 `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`를 실행한다. 실행하면 기존 결과와 체크포인트가 갱신되므로 수치 비교를 위해 압축 원본을 보관한다. 라이브러리와 하드웨어 차이로 소수점이나 모델 선정이 달라질 수 있다.
결과를 다시 만드는 순서
단계	수행하는 일
p1	원본이 없으면 `data/raw_keypoints/train_val.json`과 `test.json`의 파일 목록을 사용한다. 원본이 있으면 해시와 추출 버전을 대조한 뒤 필요한 파일만 MediaPipe Pose로 추출한다.
p1_2	파일마다 [프레임, 33, 4]의 월드 좌표 x, -y, z와 가시성을 읽는다. 양끝이 보이는 내부 1~2프레임만 선형 보간한다. 가시성 0.75 미만인 손목과 팔꿈치 프레임은 점검용으로 집계한다.
p2	미리 분리한 영상 단위 목록을 유지한다. 기본 모델은 30프레임 구간을 15프레임씩 이동한다. 다른 세 모델은 영상 양끝을 포함해 32시점으로 맞춘다.
p3	동일한 학습·검증 목록에 MLP 세 설정과 GRU를 학습한다. Adam, 학습률 0.001, 교차 엔트로피, 배치 8, 50에포크, 시드 42를 사용한다. 각 모델에서 검증 Macro-F1 최고점에 처음 도달한 가중치를 저장한다.
p4	검증 Macro-F1이 가장 높은 모델 하나만 독립 테스트에 적용한다. 동점이면 파라미터 수가 적은 모델, 그다음 실험 순서를 우선한다. 여러 구간의 softmax를 평균해 영상당 한 번 채점한다.
학습과 평가를 분리해 실행할 때는 아래 명령을 순서대로 쓴다.
```bash
python run_all.py --train-only
python start.py test
python -m scripts.diagnostics
python -m scripts.window_scores
python -m scripts.sensitivity
python -m scripts.checks
```
저장된 체크포인트로 테스트만 다시 계산할 때는 두 번째 줄부터 시작한다. 테스트 원본이 있으면 관절을 표시한 타구별 영상도 생성한다. 이때 데모에 없는 영상의 좌표는 직접 추출하므로 시간이 더 걸린다.
`scripts.checks`는 기존 사진 3장의 가시성 CSV와 합성 좌표를 사용한 전처리 단위 점검이다. 분류에 사용한 영상 수와 점수에는 포함하지 않았다.
`scripts.window_scores`는 선정된 기본 MLP의 테스트 246구간을 다시 계산해 평균과 공식 예측을 대조한다.
`scripts.sensitivity`는 학습을 마친 기본 MLP에 마지막 30프레임 구간을 보완하거나 좌우를 반전한 입력을 넣는 사후 점검이다. 모델 선택과 공식 테스트 점수에는 반영하지 않는다. 새로 학습했을 때 다른 모델을 선정하면 기본 MLP 전용 점검은 생략한다.
데이터 출처와 분할
Gourgari 등, THETIS 데이터셋의 RGB 영상 중 동작별 첫 반복(s1)만 선택했다. 원 논문은 Gourgari, S., Goudelis, G., Karpouzis, K., & Kollias, S. (2013). THETIS: Three Dimensional Tennis Shots a Human Action Dataset. IEEE CVPR Workshops, 676–681. 논문
분할	참가자 번호	기본 동작	추가 동작	사용한 영상
학습	p1~19, p32~45	98	0	98
검증	p20~25, p46~50	33	32	65
독립 테스트	p26~31, p51~55	33	33	66
주어진 자료에는 독립적으로 직접 촬영한 테스트 영상이 없어 같은 공개 데이터셋에서 서로 다른 참가자 ID를 사용했다. 원본 SHA-256과 참가자 ID의 분할 간 중복을 확인한다. 체육관이나 촬영 구도는 겹칠 수 있고, 별도 장소와 실전 랠리 성능은 확인하지 않았다.
기본 동작은 forehand_flat, backhand, flat_service다. 추가 동작은 forehand_openstands, backhand2hands, kick_service이며 순서대로 같은 세 라벨에 대응한다. 검증과 테스트에는 추가 동작을 포함했다. 슬라이스와 발리, 스매시는 제외했다.
231개 중 학습 p32_backhand_s1은 28프레임으로 짧고, 검증 p48_serkick_s1은 첫 프레임이 빠져 제외했다. 나머지 229개 영상에서는 보간을 적용할 누락이 없었다. `data/sources.csv`에 파일별 소스 URL, 참가자 ID, 분할, 길이, 해시, 사용 여부가 있다. `results/exclusions.csv`에 제외한 2건을 기록했다.
비디오를 다시 받을 필요 없이 압축된 NPZ만으로 학습과 평가가 가능하다. 각 .avi.npz 파일은 좌표 배열이며 영상 프레임은 들어 있지 않다.
관절을 표시한 데모 만들기
설치를 마친 뒤 저장소 최상위 폴더에서 실행한다. 제출한 모델의 예측이 들어 있어 다시 학습할 필요는 없다.
```bash
python -m scripts.fetch_videos --split test
python -m scripts.assemble_demo --model baseline
```
첫 번째 명령은 THETIS 테스트 원본 66개(약 164MB)를 받아 파일별 SHA-256을 확인한다. 두 번째 명령은 38개 스윙을 골라 2분 54초 분량의 영상을 만든다. 이 중 10개는 오분류다. 보고서의 테스트 점수는 66개 전체에 대한 결과다.
영상은 `results/demo/baseline/demo.mp4`에 저장한다. 상단에 정답, 예측, 확신도와 정답 여부가 나온다.
보고서 15쪽의 캡처는 같은 폴더에 저장한다. `correct.jpg`는 33번 서브(02:29.9), `incorrect.jpg`는 6번 포핸드(00:22.9)다.
영상 순서와 각 구간의 시간은 `results/demo_timeline.csv`에서 확인할 수 있다.
관절점은 어떻게 표시했나
모델은 33개 관절의 3D 좌표로 스윙을 분류한다. 화면에 점을 찍을 때는 그 관절이 실제 영상에서 어디에 보이는지 알아야 해서 MediaPipe의 2D 좌표도 따로 저장했다. `data/demo_pose.npz`에 원본 해시별로 프레임마다 33개 점의 x, y, 표시 강도가 들어 있다. 이 파일은 화면을 그릴 때만 사용한다.
스윙이 빠를 때 손목 점이 늦게 따라오는 현상이 있었다. 영상을 앞뒤로 추적해 얻은 좌표와 평활화한 좌표를 비교하고, 앞뒤 프레임에서 크게 벗어난 점의 영향을 줄였다. 주요 관절은 노란색, 연결선은 민트색으로 그렸다. 팔이 몸에 가려지는 등 위치가 불확실한 구간은 옅게 표시했다.
제공된 2D 좌표를 사용하면 바로 합성할 수 있다. 원본에서 다시 추출하려면 테스트 영상을 받은 후 `python -m scripts.pose_tracks`를 실행하고 위의 두 번째 명령을 다시 실행한다. 이때 2D 좌표 파일만 갱신한다. Cairo를 불러올 수 없는 환경에서는 OpenCV로 선과 점을 그린다. 실행 환경에 따라 글꼴과 선의 가장자리, 영상 압축 결과가 조금 다를 수 있다.
원본 전체를 복원할 때는 `python -m scripts.fetch_videos --split all`을 사용한다. 제외된 원본은 내려받지 않는다. 저장된 좌표를 재활용하지 않고 처음부터 추출하려면 새 복사본에서 전체 원본을 받은 뒤 data/raw_keypoints 폴더를 다른 위치로 옮기고 `python run_all.py --skip-zip`을 실행한다. 원본 다운로드 도중 멈췄다면 같은 다운로드 명령을 다시 실행해 완료한 후 학습한다. 이 프로젝트의 출처 점검 코드는 고정된 229개 파일을 대상으로 한다.
주요 결과와 파일
`results/comparison.csv`에 네 설정의 검증 점수가 있다. 기본 MLP에서 GRU로 바꾸는 과정에서 포핸드와 백핸드 사이의 오류는 15건에서 9건으로 줄었지만 서브 관련 오류가 0건에서 8건으로 늘었다. 세 라벨의 F1을 같은 비중으로 평균하면 기본 MLP가 가장 높았다.
`results/baseline/test/`의 metrics.json, predictions.csv, confusion.csv, confusion_matrix.png는 테스트 66개 전체를 집계했다. 행은 정답, 열은 예측이다. 오답 17건 중 16건이 포핸드와 백핸드 간 혼동이다. 기본 동작은 31/33, 변형 동작은 18/33이다.
`results/per_clip.csv`, `results/additional_checks.csv`, `results/window_scores.csv`, `results/sensitivity.csv`에서 세부 동작별 결과와 구간별 오답을 확인한다. 각 모델의 검증 폴더에는 history.csv와 settings.json이 있다.
`checkpoints/`에는 네 모델의 .pth 가중치가 있다. `python -m scripts.package_release`는 필요한 목록만 모아 deliverables/Tennis_GitHub.zip을 생성한다. 원본 영상, 데모, 개인 폴더는 제외한다.
구현 범위
수업 final_project의 3D 월드 좌표와 y축 반전, 30/15 구간 구성, 은닉층 128·64의 ActionMLP, 구간 확률 평균을 유지했다. 고정 분할, 품질 점검, 32시점 전처리, 변화량, GRU, 영상별 검증과 모델 선정, 시각화와 재현 코드는 TennisStart 실습 프로젝트를 바탕으로 확장했다. 공개 자료 선별, 코드 작성·실행 및 보고서 정리에 ChatGPT의 도움을 받았다.
