# 開発状況 2026-11-23: 残差・接線の整合性検証

## 目的

随伴法やパラメータ感度を信頼して使うには、状態方程式の残差 \(R(x)\) と、Newton法・随伴法で使う接線 \(J=\partial R/\partial x\) が同じ離散化から得られていなければならない。

この確認は、場の値を復元するfield recovery APIとは別の検証段階である。まず材料応答、要素残差、全体残差、連成KKTブロックの順に、接線作用 \(Jv\) と中心有限差分

\[
  \frac{R(x+h v)-R(x-h v)}{2h}
\]

を照合する。

## 今回追加した検証

- 温度依存熱伝導率 \(k(T)\) の全体熱収支残差と接線を、非一様温度場で有限差分照合する。定常体積項に加え、後退Euler型の容量項 \(C(T-T_n)/\Delta t\) も含める。
- 上記をscikit-femとscikit-fem-nativeの両組み立て経路で実行し、要素寄与の全体scatterと自由度順序も通して検証する。
- 実際のTet4組み立てから得た熱弾性連成KKTについて、熱膨張ブロック、温度方程式側の変位速度ブロック、機械・温度拘束を含む行列作用を、組み立てた連成残差の中心差分と照合する。
- 汎用二場非線形評価器について、各場の対角接線と相互作用ブロックを、連結残差の中心差分と照合する。
- Newtonソルバーと直接検証が同じ実装を使うよう、非線形熱残差・接線評価を `evaluate_nonlinear_thermal_balance` にまとめた。評価結果は `NonlinearThermalEvaluation` として残差と疎接線を返す。

## 既存の材料・要素接線検証

skfem-nativeには、今回の全体連成テストより低い層の有限差分テストが既にある。

- St. Venant–Kirchhoff材料点接線: `tests/test_material_models.py`
- Neo-Hookean材料点応答およびTet4/Tet10/Hex27 assembler接線: `tests/test_nonlinear_neo_hookean_material.py`
- J2塑性の整合接線、材料点/assembler応答: `tests/test_nonlinear_j2_plasticity.py`
- 温度依存熱伝導の要素接線: `tests/test_shared_weakforms.py`
- Tet4 total-Lagrangian要素接線: `packages/kktkit/tests/test_tet4_stvenant_kirchhoff_kernel.py`
- Tet10 total-Lagrangian要素接線: `packages/kktkit/tests/test_tet10.py`

したがって今回の追加は材料点テストの重複ではなく、熱の全体残差へのscatter、連成ブロックの符号・配置、およびKKT拘束行列まで検査範囲を広げるもの。

## 全体自由度の非線形構造接線

追加で全体自由度 assembler を有限差分検証した。

- Neo-Hookean: `NeoHookeanAssembler` の残差・疎接線を、Tet4/Tet10/Hex8/Hex20/Hex27で方向差分照合する。複数セルの全体scatterを含む。
- J2塑性: `J2PlasticityAssembler` の全体残差・接線を同じ5要素族で照合する。材料状態は摂動間で固定し、試行応答がcommitted stateを変更しないことも確認する。
- kktkitのJ2 Tet4 adapter: scikit-femとscikit-fem-nativeの両経路で全体接線を方向差分照合する。両経路でtrial historyのrollback後にcommitできることも確認する。
- StVK: kktkit `TotalLagrangianTetAssembler` で2つのTet4を共有節点で接続し、global residual scatter後の全体接線を方向差分照合する。skfem-nativeのTet4/Tet10/Hex8 StVK element kernelにも局所差分テストがある。
- 非線形熱弾性KKT: Tet4 StVK全体残差、温度依存熱伝導 `k(T)`、後退Euler容量項、機械側の熱膨張ブロック、熱側の変位速度ブロック、および両場の拘束を一つの残差に組み合わせ、全KKT接線作用を中心差分照合する。scikit-femとscikit-fem-nativeの両熱assembly backendで通す。

StVKのTet10/Hex8は現状element kernelまでで、production global assemblerは提供されていない。そのため、これらの要素については全体DOF assemblyの接線一致を主張しない。

## 実行結果

2026-11-23に次を実行した。

```text
PYENV_VERSION=kktkit-opt python -m pytest -q \
  packages/kktkit/tests/test_thermal_conduction.py \
  packages/kktkit/tests/test_coupled_linear.py
31 passed
```

```text
PYENV_VERSION=kktkit-opt python -m pytest -q -rA \
  packages/skfem-native/tests/test_material_models.py \
  packages/skfem-native/tests/test_nonlinear_neo_hookean_material.py \
  packages/skfem-native/tests/test_nonlinear_j2_plasticity.py \
  packages/skfem-native/tests/test_shared_weakforms.py
21 passed, 5 skipped
```

5件のskipは、J2のscikit-fem parity APIが未実装であるための既存skip。

全体非線形構造検証を含む再実行:

```text
packages/kktkit/tests/test_thermal_conduction.py
packages/kktkit/tests/test_coupled_linear.py
packages/kktkit/tests/test_geometric_nonlinear_package.py
packages/kktkit/tests/test_skfem_j2.py
44 passed
```

```text
packages/skfem-native/tests/test_material_models.py
packages/skfem-native/tests/test_nonlinear_neo_hookean_material.py
packages/skfem-native/tests/test_nonlinear_j2_plasticity.py
packages/skfem-native/tests/test_shared_weakforms.py
packages/skfem-native/tests/test_tet4_stvenant_kirchhoff_kernel.py
packages/skfem-native/tests/test_tet10_elasticity_kernel.py
packages/skfem-native/tests/test_hex8_linear_elasticity_kernel.py
36 passed, 5 skipped
```

Neo-Hookean要素族を5種へ広げた後の該当module再実行は `8 passed`。

## 随伴法へ進む前に残る検証

- StVKのTet10/Hex8にはelement kernelがあるがproduction global assemblerがない。将来そのassemblerを実装する場合は、要素scatterを含む全体接線を有限差分検証する。
- 今回の連成差分テストは、非線形StVK内部力と温度依存熱伝導を、現行の線形熱膨張・変位速度連成ブロックへ結合した離散残差を対象にする。熱膨張そのものを有限ひずみ構成則へ組み込んだ、完全な有限ひずみ熱弾性材料モデルの検証ではない。
- `solve_transient_thermoelastic` は現在、Kelvin–Voigt散逸熱を機械・熱の交互更新で評価する。散逸熱を含む完全なmonolithic接線は返されず、今回の差分テスト対象外。
- 接触active-setの切替点は非滑らかである。固定active set内の接線検証と、active setが変化する箇所の感度解釈を分ける必要がある。
- 有限差分によるパラメータ感度照合は、温度依存熱伝導率の傾き、Neo-Hookeanの \(\mu,\lambda\)、準静的熱弾性KKTの熱膨張係数に限る。他の材料則、境界条件、荷重、連成パラメータごとに \(R_p\) の定義と検証が必要。

## 非線形熱伝導のパラメータ感度検証

上記の残差・接線検証に続き、随伴勾配をパラメータ摂動後の再解析結果と照合した。

- Tet4の小規模定常熱伝導問題で、温度依存熱伝導率
  \(k(T,p)=k_0[1+p(T-T_0)]\) の傾き \(p\) を設計パラメータとする。
- 目的関数は内部温度自由度の平均値。skfemntvの材料カーネルに、状態を固定した解析的な要素残差微分 \(\partial R_e/\partial p\) を追加し、kktkit側で全体残差へscatterする。
- 組み立てた \(R_p\) を、状態を固定して \(p\pm h\) で評価した全体残差の中心差分と照合する。さらに \(R_p\) と全体接線から `solve_adjoint` / `compute_parameter_sensitivity` で得た \(dJ/dp\) を、各 \(p\pm h\) で非線形定常問題を解き直した目的関数の中心差分と比較する。
- 同じ比較をscikit-femとscikit-fem-nativeの両assembly backendで実行する。対応テストは `packages/kktkit/tests/test_sensitivity.py`。
- この検証は滑らかな材料パラメータに対する一つの熱問題を対象とする。材料パラメータ微分を自動生成するAPI、構造材料の設計感度、接触active-set切替を含む感度、連成非線形KKTのパラメータ感度まで検証済みという意味ではない。
- 材料カーネルの `integrate_relative_slope_residual_derivative` は、熱伝導率傾きという明示したパラメータ専用の微分であり、任意の材料パラメータを自動微分する一般APIではない。

実行結果:

```text
PYENV_VERSION=kktkit-opt PYTHONPATH=packages/skfem-native/python:packages/kktkit/src:packages/kktkit-composer/src \
  MPLCONFIGDIR=/tmp/mpl-sensitivity-verify python -m pytest -q \
  packages/kktkit/tests/test_sensitivity.py \
  packages/kktkit/tests/test_thermal_conduction.py
30 passed
```

解析的 \(R_p\) カーネルの追加後、関連する回帰テストをまとめて再実行:

```text
packages/skfem-native/tests/test_shared_weakforms.py
packages/kktkit/tests/test_sensitivity.py
packages/kktkit/tests/test_thermal_conduction.py
37 passed
```

差分幅を変える開発検証スクリプト:
`packages/kktkit/verification/adjoint-sensitivity/verify_nonlinear_thermal_sensitivity.py`
説明と実行方法: `packages/kktkit/verification/adjoint-sensitivity/README.md`。
2026-11-23の実行では、両backendとも随伴勾配は約 `6.229091667428`。解析的 \(R_p\) と固定状態の残差差分との相対誤差は、\(h=10^{-4}\) で約 `6e-14`。直接再解析差分との勾配相対誤差は、\(h=10^{-2}\) で約 `1.53e-4`、\(h=10^{-4}\) で約 `6.13e-9` まで減少した。これは今回の滑らかな小規模問題における差分幅収束の結果であり、一般の問題で同じ収束率を保証するものではない。

## Neo-Hookean材料パラメータ感度

Neo-Hookean材料点で \(\mu\) と \(\lambda\) に対する応力微分を追加し、assemblerで内部力残差への微分をscatterする経路を用意した。

- \(\partial P/\partial\mu=F-F^{-T}\)
- \(\partial P/\partial\lambda=\log(\det F)F^{-T}\)
- `NeoHookeanMaterial.stress_parameter_derivative` が材料点微分を返す。
- `NeoHookeanAssembler.residual_parameter_derivative` が固定変位で全体内部力残差のパラメータ微分を組み立てる。
- Tet4の一自由度非線形平衡問題で、解析的全体 \(R_p\) を固定状態の残差中心差分と照合し、随伴変位感度を材料パラメータ変更後の再解析中心差分と比較する。
- 材料点・Tet4/Hex8 assemblerの \(\mu,\lambda\) 微分を個別に有限差分照合する。

検証スクリプト:
`packages/kktkit/verification/adjoint-sensitivity/verify_neo_hookean_parameter_sensitivity.py`

```text
packages/skfem-native/tests/test_nonlinear_neo_hookean_material.py
14 passed
```

両感度経路と熱/Neo-Hookeanの関連テストをまとめた実行:

```text
packages/skfem-native/tests/test_nonlinear_neo_hookean_material.py
packages/skfem-native/tests/test_shared_weakforms.py
packages/kktkit/tests/test_sensitivity.py
packages/kktkit/tests/test_thermal_conduction.py
packages/kktkit/tests/test_coupled_linear.py
60 passed
```

2026-11-23の開発検証では、\(h=10^{-4}\) で解析的 \(R_p\) と残差差分の相対誤差は \(\mu\) で約 `1.3e-11`、\(\lambda\) で約 `1.1e-11`。随伴勾配と再解析差分の相対誤差は、それぞれ約 `1.7e-9` と `1.1e-11` だった。

## 熱弾性連成KKTのパラメータ感度

準静的熱弾性の後退Euler 1ステップKKTにおいて、熱膨張係数 \(\alpha\) に対する感度を追加検証した。

- Tet4 cube上で左面の温度変化を0に固定し、体積熱源を与える。機械自由度は一つだけ自由とし、残りは拘束する。
- productionの `solve_quasistatic_thermoelastic` と同じ容量項および変位速度couplingを持つKKTを独立に組み、両経路の変位・温度解が一致することを確認する。
- 熱膨張coupling行列 \(C(\alpha)\) は \(\alpha\) に比例する。1ステップ目のKKT残差微分は機械ブロック \(-C(\alpha)\theta/\alpha\)、熱ブロック \((T_{ref}/\Delta t)C(\alpha)^Tu/\alpha\)、拘束ブロック0となる。
- 解析的な全KKT \(R_p\) を、同じKKT状態に対して \(\alpha\pm h\) で再組み立てた行列作用の中心差分と比較する。
- 随伴勾配を \(\alpha\pm h\) でKKTを再組み立て・再求解した変位差分と照合する。scikit-femとscikit-fem-nativeの両backendで実行する。
- 検証スクリプトは `packages/kktkit/verification/adjoint-sensitivity/verify_thermoelastic_coupling_sensitivity.py`。

2026-11-23の実行では、両backendの随伴勾配は約 `8.493630262271e-3`。最小刻み幅 \(h=10^{-6}\) での再解析差分との勾配相対誤差は約 `7.9e-9`、解析的 \(R_p\) と固定状態の差分との相対誤差は約 `6e-14` 以内だった。

この小規模検証は準静的な線形弾性の1ステップ問題に限定され、Kelvin–Voigt散逸熱フィードバックや完全非線形熱弾性構成則のパラメータ感度は対象外。

現段階では「随伴法に必要な接線が全面的に検証済み」とはしない。各残差経路の接線を確認し、未検証の連成や非滑らかな遷移を明示したうえで感度解析へ進む。

## Kelvin–Voigt散逸熱源の速度接線

Kelvin–Voigt粘性散逸を熱源に変換する要素カーネルに、変位速度に対する解析的接線を追加した。局所熱源・接線をkktkit側で全体熱自由度×機械自由度の疎行列へscatterする経路も用意した。

- 要素接線を合成要素データで中心有限差分と照合する。
- 全体熱源接線の方向作用を全体熱源の中心差分と、scikit-fem／scikit-fem-native両backendで照合する。
- さらに動的な1時間ステップ全体の残差接線を照合する。Newmarkの速度・加速度、熱弾性の非対角coupling、Kelvin–Voigt熱源の速度微分、力学拘束を含め、KKT行列の方向作用を連成残差の中心差分と比較する。任意状態に加え、production固定点solverが返す収束状態でも照合する。
- 開発用の刻み幅検証スクリプト: `packages/kktkit/verification/adjoint-sensitivity/verify_kelvin_voigt_heat_source_tangent.py`。実行方法と対象範囲は同ディレクトリのREADMEに記載。
- 関連テストの実行結果: `packages/skfem-native/tests/test_shared_weakforms.py` と `packages/kktkit/tests/test_thermal_conduction.py` を合わせて **36 passed**。全時間ステップ接線の追加テスト単体は両backendで **2 passed**。
- 2026-11-23の刻み幅検証では、相対誤差は (h=10^{-4}) でscikit-femが `2.62e-12`、scikit-fem-nativeが `1.81e-12`。最小刻み (h=10^{-6}) では両方約 `9.14e-11` となり、丸め誤差の影響が見える。

## Kelvin–Voigt熱フィードバックを含む時間積分随伴

2ステップの動的熱弾性問題で、拡張状態 \((u,v,a,T,\lambda)\) の履歴残差と解析的な下二重対角Jacobianを構成した。対角ブロックは機械平衡・熱収支・拘束・Newmark運動学、隣接時間ステップ間ブロックは温度容量項とNewmark履歴項から作る。Kelvin–Voigt熱源の速度接線も熱収支へ含める。体積熱源倍率に対する最終時刻の平均温度随伴感度を、production solverで倍率を変えて再解析した中心差分と比較した。問題設定・solver結果・感度指標はdataclassにまとめた。

- 解析的履歴Jacobianの方向作用を、連成履歴残差の中心差分と照合する。production solverの収束状態がこの履歴残差を満たすことも確認する。
- 2026-11-23の実行では、両backendの随伴勾配は約 `1.999972197077e-3`。差分刻み (10^{-2}) から (3\times10^{-4}) の直接再解析勾配との相対誤差は最大約 `1.12e-12`。履歴Jacobian作用誤差は最大約 `2.3e-14`、履歴残差ノルムは最大約 `2.8e-15`、随伴方程式の相対残差は最大約 `9.6e-16`。
- 実行スクリプト: `packages/kktkit/verification/adjoint-sensitivity/verify_thermoelastic_transient_adjoint.py`。設定と適用範囲は同ディレクトリのREADMEを参照。

この感度検証は線形弾性のproduction transient solverに限定される。kktkitには別経路として材料非線形・幾何学的非線形assemblerと、残差・接線ブロックを受け取る汎用 `CoupledNewtonEvaluator` があるが、それらは現行の熱弾性時間積分solverへ接続されていない。両非線形を連成過渡解析で扱うには、各時間ステップの機械内部力残差と整合接線を受け取り、熱側の連成微分と合わせて同じ残差評価に組み立てる必要がある。

## 非線形熱弾性をCoupled Newtonへ渡す型付き境界

`ThermoelasticPhysicsEvaluation` は機械／熱残差と、変位・温度・速度に対する一貫接線を保持する。`ThermoelasticStepNewtonEvaluator` はその評価にNewmarkの速度・加速度連鎖則と慣性項を加え、既存の `CoupledNonlinearEvaluation` に変換する。Newtonのfield/coupling assemblyと、load pathのtransactional commit/rollbackは既存APIを使う。

- この接続面により、material/geometric nonlinear evaluatorは物理ごとの残差・接線を返せば同じCoupled Newton経路へ渡せる設計になった。
- 三次の機械内部力と二次速度依存の散逸発熱を持つ小規模モデルで、Newmark連鎖を含むcoupled tangentを中心有限差分照合し、`solve_coupled_newton`が収束することを確認した。
- さらにTotal-Lagrangian Tet4、Neo-Hookean、J2 assemblerの実残差・接線を型付き境界へ渡し、熱側の変位依存項を含む全連成接線作用を中心有限差分と照合した。
- `packages/kktkit/tests/test_thermoelastic_nonlinear.py` と既存のcoupled-linear/geometric-nonlinear回帰テスト: **20 passed**。
- これは各機械assemblerの接線を連成Newtonの入力形式へ渡せることの検証であり、温度依存構成則、熱膨張、塑性発熱を実装した物理的な非線形熱弾性モデルではない。現行production `solve_transient_thermoelastic` も線形剛性ベース。次は物理的な熱膨張連成残差・接線を組み、時間step solverへ統合する。

## Total-Lagrangian StVKの熱弾性要素assembly

有限変形StVK材料に温度変化に線形な等方熱固有ひずみを加える
`ThermoelasticStVenantKirchhoffMaterial` と、Tetメッシュ上のvector displacement/scalar temperature
Basisを受け取る `ThermoelasticStVenantKirchhoffAssembler` を追加した。材料構成則は
`E_mech = 0.5 * (F.T @ F - I) - alpha * dT * I`、`S = lambda * tr(E_mech) * I + 2 * mu * E_mech`、
`P = F @ S`。assemblerは機械残差、(K_{uu})、(K_{uT}) と、自由エネルギーから導いた可逆entropy-rate
残差、(K_{Tu})、(K_{TT}) を組み立てる。熱伝導・通常の熱容量は独立した既存熱operatorとして扱う。
kktkitの `AssembledThermoelasticStepPhysics` がこれらを熱容量・熱伝導・荷重と合成し、
`ThermoelasticStepNewtonEvaluator` からCoupled Newton用残差・接線へ渡す。

- 材料点の (dP/dF)、(dP/d\Delta T) と、共有DOFを持つ複数Tet要素の全5ブロック方向接線を中心有限差分で照合した。
- kktkit adapterへ渡した全残差・全coupling tangentの方向作用も中心有限差分と照合した。
- kktkitのCoupled load pathを使い、機械Dirichlet・基準温度Dirichlet・機械荷重・体積熱源を持つ1 Tetの1時間stepを4 load incrementsで収束させた。機械/熱残差とDirichlet反力を含む全体熱収支を確認した。
- さらに3物理時間stepの加熱・冷却を `solve_nonlinear_thermoelastic_transient` で逐次解いた。StepごとにStVK physics・拘束を構成し、各stepでNewton収束後に確定する。熱容量エネルギーと自由エネルギー由来entropyの時間積分が端点差へ一致すること、熱源・伝導・温度Dirichlet反力を含む熱収支が閉じることを照合した。
- 検証: native material/assemblyとkktkit nonlinear bridge関連で **24 passed**。coupled-linearおよび既存geometric-nonlinear回帰は **16 passed**（合わせて **40 passed**）。
- StVK assemblyを新しい非線形時間step APIへ接続し、3 step加熱・冷却を再実行した。最大機械/熱KKT残差はそれぞれ `1.96e-12` / `3.53e-13`、熱収支残差は `1.45e-13`。関連kktkitテスト **54 passed**、kktkit通常suite **859 passed, 1 skipped, 7 deselected**、skfem-native全suite **759 passed, 164 skipped**。
- これは小規模Tetで非線形過渡APIまで通した検証であり、既存の線形 `solve_transient_thermoelastic` は変更していない。熱側の離散収支を検証したもので、機械外力仕事を含む全系エネルギー定理は未検証。
- 熱固有ひずみは ΔT に対する線形モデルである。大きな熱伸長を扱う有限ひずみの乗法分解モデルとは区別する。
