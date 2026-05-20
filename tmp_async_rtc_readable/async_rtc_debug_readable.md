# async_rtc_debug 可读版

- 源文件: `/home/user/Downloads/async_rtc_debug.jsonl`
- 总记录数: `44`
- 事件类型: `predict_rtc`
- phase 统计: `{'rebootstrap': 1, 'worker': 43}`
- chunk horizon: `50`
- action dim: `14`
- 14 维顺序: `right_joint_1..7, left_joint_1..7`
- 预测耗时统计: min `0.1702s`, mean `0.1867s`, median `0.1834s`, max `0.3145s`

## 字段含义

- `phase`: `rebootstrap` 表示重启/重新引导时的首段预测，`worker` 表示后台异步线程中的常规预测。
- `chunk_serial_before`: 预测发生前，当前正在执行的是第几个 chunk。
- `idx_before`: 预测开始时，当前 chunk 已执行到第几步。
- `d_used`: 为了补偿推理耗时，本次新 chunk 开头有多少步会被跳过/视为已过时。
- `inference_delay`: 本次预测时注入给 RTC 的 delay 参数。
- `exec_horizon_kw`: 本次让策略实际展开的 horizon 参数。
- `chunk_raw`: 模型原始输出的 50x14 动作序列。

## 总览

### 记录 1 | rebootstrap | 2026-05-12 19:32:37

- chunk_serial_before=`0`, idx_before=`None`, d_used=`None`, inference_delay=`0`, exec_horizon_kw=`50`
- predict_wall_s=`0.3145`
- prev_chunk_left_over: `no`; shape=`None`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.3679, -0.9838, 0.0585, -0.729, 1.2002, -1.6308, -1.0196, 0.5028, -0.8085, -0.2343, -0.2371, -1.1829, 0.8435, -1.0068]
mid   = [-1.0708, -0.4145, -0.2251, -0.5712, 0.2645, -0.8877, 1.0111, 0.171, 0.2121, -0.2881, 0.392, -0.1283, 0.0927, 0.9919]
last  = [-0.8889, 0.5521, 0.1119, -0.2642, -0.0628, -0.6298, -0.7098, -0.1135, 0.6881, -0.1746, 0.5645, -0.317, -0.0342, -1.0026]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4790, right_joint_2=+1.5359, right_joint_3=+0.0534, right_joint_4=+0.4648, right_joint_5=-1.2630, right_joint_6=+1.0010, right_joint_7=+0.3098, left_joint_1=-0.6162, left_joint_2=+1.4966, left_joint_3=+0.0596, left_joint_4=+0.8015, left_joint_5=+0.8660, left_joint_6=-0.8777, left_joint_7=+0.0042
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3932, -0.8809], right_joint_2=[-0.9838, 0.5521], right_joint_3=[-0.2351, 0.1250], right_joint_4=[-0.7290, -0.2642], right_joint_5=[-0.0730, 1.2002], right_joint_6=[-1.6308, -0.6075], right_joint_7=[-1.0196, 1.0125], left_joint_1=[-0.1254, 0.5028], left_joint_2=[-0.8085, 0.6965], left_joint_3=[-0.3962, -0.1712], left_joint_4=[-0.2371, 0.5867], left_joint_5=[-1.1829, -0.0647], left_joint_6=[-0.0642, 0.8435], left_joint_7=[-1.0068, 1.0096]
```

### 记录 2 | worker | 2026-05-12 19:32:38

- chunk_serial_before=`1`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1909`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1463, -0.5707, -0.1507, -0.5989, 0.2904, -1.0087, 1.0075, 0.2734, -0.0154, -0.3739, 0.378, -0.0604, 0.0764, 1.0054]
mid   = [-0.9245, 0.3195, -0.1683, -0.1881, -0.0162, -0.7262, 1.0148, -0.093, 0.5702, -0.0674, 0.2153, 0.0498, -0.1328, 1.0017]
last  = [-0.7199, 0.3656, -0.1374, -0.0173, 0.0049, -0.5627, -1.0047, -0.1377, 0.654, 0.0476, 0.2742, -0.1317, -0.0731, -0.9983]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4264, right_joint_2=+0.9363, right_joint_3=+0.0133, right_joint_4=+0.5817, right_joint_5=-0.2856, right_joint_6=+0.4459, right_joint_7=-2.0122, left_joint_1=-0.4111, left_joint_2=+0.6694, left_joint_3=+0.4214, left_joint_4=-0.1038, left_joint_5=-0.0713, left_joint_6=-0.1495, left_joint_7=-2.0037
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1463, -0.7199], right_joint_2=[-0.5707, 0.5336], right_joint_3=[-0.2134, -0.1230], right_joint_4=[-0.6125, 0.0051], right_joint_5=[-0.0526, 0.2970], right_joint_6=[-1.0087, -0.5487], right_joint_7=[-1.0120, 1.0182], left_joint_1=[-0.1632, 0.2734], left_joint_2=[-0.0154, 0.8545], left_joint_3=[-0.3739, 0.1795], left_joint_4=[0.0026, 0.4176], left_joint_5=[-0.1317, 0.0953], left_joint_6=[-0.1816, 0.0764], left_joint_7=[-1.0161, 1.0090]
```

### 记录 3 | worker | 2026-05-12 19:32:38

- chunk_serial_before=`2`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1821`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.0523, 0.0827, -0.1491, -0.3193, 0.057, -0.8705, 1.0137, -0.0152, 0.3975, -0.1939, 0.3955, 0.0262, -0.1296, 1.0011]
mid   = [-0.8924, 0.5846, 0.0856, -0.2118, -0.0683, -0.7903, -0.5238, -0.1333, 0.8725, 0.1025, 0.074, -0.1302, -0.0106, -0.9484]
last  = [-0.665, -0.0963, -0.13, -0.3627, -0.1498, -0.7296, -1.0074, -0.3212, 0.1527, -0.2027, 0.2341, 0.0556, -0.1592, -1.0132]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.3872, right_joint_2=-0.1790, right_joint_3=+0.0190, right_joint_4=-0.0433, right_joint_5=-0.2068, right_joint_6=+0.1410, right_joint_7=-2.0211, left_joint_1=-0.3060, left_joint_2=-0.2448, left_joint_3=-0.0089, left_joint_4=-0.1614, left_joint_5=+0.0294, left_joint_6=-0.0296, left_joint_7=-2.0142
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.0523, -0.6650], right_joint_2=[-0.0963, 0.6195], right_joint_3=[-0.1491, 0.2686], right_joint_4=[-0.3634, -0.1807], right_joint_5=[-0.1994, 0.0570], right_joint_6=[-0.8705, -0.7296], right_joint_7=[-1.0164, 1.0153], left_joint_1=[-0.3212, -0.0152], left_joint_2=[0.1527, 0.8725], left_joint_3=[-0.2027, 0.1103], left_joint_4=[0.0716, 0.4054], left_joint_5=[-0.1302, 0.1830], left_joint_6=[-0.1951, -0.0013], left_joint_7=[-1.0156, 1.0119]
```

### 记录 4 | worker | 2026-05-12 19:32:39

- chunk_serial_before=`3`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1839`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.9423, 0.433, 0.006, -0.2059, -0.0545, -0.7875, 0.9865, -0.1387, 0.7576, 0.0713, 0.0982, -0.0459, -0.0779, 0.9253]
mid   = [-0.862, 0.4412, 0.1202, -0.1511, -0.1144, -0.6404, -0.9969, -0.1364, 0.6186, 0.1047, 0.0852, 0.0912, -0.0068, -1.0018]
last  = [-0.2199, -0.2222, -0.4009, -0.2413, 0.1519, -0.5234, -1.005, -0.4663, -0.0918, -0.4328, 0.2146, -0.0802, -0.2506, -1.007]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.7224, right_joint_2=-0.6553, right_joint_3=-0.4069, right_joint_4=-0.0354, right_joint_5=+0.2063, right_joint_6=+0.2642, right_joint_7=-1.9915, left_joint_1=-0.3276, left_joint_2=-0.8494, left_joint_3=-0.5042, left_joint_4=+0.1164, left_joint_5=-0.0343, left_joint_6=-0.1726, left_joint_7=-1.9323
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.9423, -0.2199], right_joint_2=[-0.2355, 0.5763], right_joint_3=[-0.4009, 0.2014], right_joint_4=[-0.2772, -0.1431], right_joint_5=[-0.1194, 0.1783], right_joint_6=[-0.7900, -0.5234], right_joint_7=[-1.0078, 0.9865], left_joint_1=[-0.4721, -0.1262], left_joint_2=[-0.1086, 0.8975], left_joint_3=[-0.4328, 0.1190], left_joint_4=[0.0030, 0.2146], left_joint_5=[-0.0875, 0.1270], left_joint_6=[-0.2749, 0.0208], left_joint_7=[-1.0124, 0.9253]
```

### 记录 5 | worker | 2026-05-12 19:32:40

- chunk_serial_before=`4`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1714`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.9125, 0.5828, 0.0074, -0.1863, -0.0713, -0.7695, -0.9939, -0.1337, 0.897, 0.1123, 0.0968, 0.022, -0.0011, -0.9999]
mid   = [-0.7691, -0.4086, -0.2305, -0.4503, -0.0708, -0.6918, -0.9912, -0.3403, -0.0444, -0.2026, 0.1211, 0.1172, -0.0338, -1.0017]
last  = [-0.4971, -0.7116, -0.5586, -0.4413, 0.1024, -0.5552, -0.2538, -0.476, 0.0579, -0.3332, 0.3034, 0.077, -0.1346, 0.855]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4154, right_joint_2=-1.2945, right_joint_3=-0.5661, right_joint_4=-0.2549, right_joint_5=+0.1737, right_joint_6=+0.2143, right_joint_7=+0.7401, left_joint_1=-0.3424, left_joint_2=-0.8391, left_joint_3=-0.4455, left_joint_4=+0.2066, left_joint_5=+0.0551, left_joint_6=-0.1334, left_joint_7=+1.8549
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.9137, -0.4471], right_joint_2=[-0.7116, 0.5828], right_joint_3=[-0.6227, 0.2837], right_joint_4=[-0.4610, -0.1778], right_joint_5=[-0.1257, 0.1024], right_joint_6=[-0.7695, -0.5347], right_joint_7=[-1.0023, -0.2538], left_joint_1=[-0.5035, -0.1239], left_joint_2=[-0.1044, 0.8970], left_joint_3=[-0.3949, 0.1364], left_joint_4=[0.0545, 0.3160], left_joint_5=[0.0220, 0.2027], left_joint_6=[-0.1346, 0.0010], left_joint_7=[-1.0070, 0.8550]
```

### 记录 6 | worker | 2026-05-12 19:32:41

- chunk_serial_before=`5`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1825`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.8486, 0.2323, 0.2587, -0.3279, -0.1015, -0.7336, -0.994, -0.1813, 0.2946, 0.1171, 0.0705, 0.1977, 0.002, -1.0073]
mid   = [-0.425, -0.3585, -0.7447, -0.2044, 0.0906, -0.4183, -0.9962, -0.5922, -0.0574, -0.5386, 0.4007, -0.0176, -0.2201, -1.0026]
last  = [-0.2673, -0.1289, -0.6444, -0.318, 0.3083, -0.6094, -0.9975, -0.5269, -0.0866, -0.6026, 0.3851, -0.0362, -0.2315, 1.0017]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5814, right_joint_2=-0.3612, right_joint_3=-0.9032, right_joint_4=+0.0099, right_joint_5=+0.4098, right_joint_6=+0.1242, right_joint_7=-0.0034, left_joint_1=-0.3456, left_joint_2=-0.3812, left_joint_3=-0.7197, left_joint_4=+0.3146, left_joint_5=-0.2339, left_joint_6=-0.2334, left_joint_7=+2.0090
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.8486, -0.2257], right_joint_2=[-0.5859, 0.2323], right_joint_3=[-0.7736, 0.2587], right_joint_4=[-0.4064, -0.1846], right_joint_5=[-0.1088, 0.3113], right_joint_6=[-0.7336, -0.4005], right_joint_7=[-1.0157, 1.0035], left_joint_1=[-0.5923, -0.1813], left_joint_2=[-0.1605, 0.2946], left_joint_3=[-0.6223, 0.1171], left_joint_4=[0.0363, 0.4361], left_joint_5=[-0.0362, 0.1977], left_joint_6=[-0.2315, 0.0033], left_joint_7=[-1.0082, 1.0093]
```

### 记录 7 | worker | 2026-05-12 19:32:42

- chunk_serial_before=`6`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1934`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.5336, -0.4763, -0.5686, -0.2989, 0.0076, -0.5069, -0.994, -0.5211, -0.0719, -0.4185, 0.2576, 0.0211, -0.1446, -1.0022]
mid   = [-0.2544, -0.282, -0.4183, -0.3091, -0.004, -0.5293, -1.0015, -0.4713, -0.1052, -0.5381, 0.3594, 0.1094, -0.15, 0.9906]
last  = [-0.1886, 0.1247, -0.5235, -0.2726, 0.3416, -0.6892, -0.9985, -0.6141, 0.3629, -0.2949, 0.2832, -0.1479, -0.2637, -0.0647]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.3450, right_joint_2=+0.6010, right_joint_3=+0.0451, right_joint_4=+0.0263, right_joint_5=+0.3340, right_joint_6=-0.1823, right_joint_7=-0.0045, left_joint_1=-0.0930, left_joint_2=+0.4348, left_joint_3=+0.1236, left_joint_4=+0.0256, left_joint_5=-0.1690, left_joint_6=-0.1191, left_joint_7=+0.9375
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.5336, -0.1886], right_joint_2=[-0.5685, 0.1258], right_joint_3=[-0.7353, -0.3737], right_joint_4=[-0.3761, -0.2098], right_joint_5=[-0.0227, 0.3459], right_joint_6=[-0.7055, -0.4298], right_joint_7=[-1.0088, 1.0033], left_joint_1=[-0.6141, -0.4688], left_joint_2=[-0.1489, 0.3629], left_joint_3=[-0.5381, -0.2949], left_joint_4=[0.2576, 0.4127], left_joint_5=[-0.1479, 0.1096], left_joint_6=[-0.2637, -0.1379], left_joint_7=[-1.0063, 1.0051]
```

### 记录 8 | worker | 2026-05-12 19:32:42

- chunk_serial_before=`7`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1897`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.4483, -0.4362, -0.5972, -0.2658, 0.0584, -0.4592, 0.9068, -0.5275, -0.0481, -0.4998, 0.392, 0.0847, -0.1604, 0.6713]
mid   = [-0.1804, 0.0865, -0.571, -0.1616, 0.3381, -0.5293, -1.0033, -0.4929, -0.1452, -0.6789, 0.4312, 0.0519, -0.1554, 1.0045]
last  = [-0.1639, 0.0868, -0.5983, -0.1389, 0.3508, -0.5399, -1.0045, -0.5566, 0.0851, -0.2442, 0.2325, -0.0963, -0.0849, -1.0147]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.2844, right_joint_2=+0.5230, right_joint_3=-0.0011, right_joint_4=+0.1268, right_joint_5=+0.2925, right_joint_6=-0.0808, right_joint_7=-1.9113, left_joint_1=-0.0291, left_joint_2=+0.1332, left_joint_3=+0.2556, left_joint_4=-0.1595, left_joint_5=-0.1810, left_joint_6=+0.0756, left_joint_7=-1.6859
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.4483, -0.1571], right_joint_2=[-0.5334, 0.0999], right_joint_3=[-0.6061, -0.3171], right_joint_4=[-0.3833, -0.1369], right_joint_5=[0.0104, 0.3508], right_joint_6=[-0.5601, -0.4592], right_joint_7=[-1.0078, 0.9674], left_joint_1=[-0.5566, -0.4599], left_joint_2=[-0.1795, 0.1781], left_joint_3=[-0.6824, -0.2442], left_joint_4=[0.2325, 0.5519], left_joint_5=[-0.0963, 0.0957], left_joint_6=[-0.1912, -0.0849], left_joint_7=[-1.0147, 1.0144]
```

### 记录 9 | worker | 2026-05-12 19:32:43

- chunk_serial_before=`8`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1778`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.2161, -0.038, -0.4174, -0.2558, 0.192, -0.5469, -1.003, -0.46, -0.1259, -0.6331, 0.4107, 0.0797, -0.1358, 1.0001]
mid   = [-0.2434, 0.1579, -0.5639, -0.2041, 0.2881, -0.6133, -1.0013, -0.5263, 0.2406, -0.5703, 0.413, 0.1394, -0.1978, -1.0087]
last  = [-0.2421, 0.1477, -0.546, -0.2001, 0.3259, -0.6351, -1.0106, -0.6846, 0.8513, 0.6375, -0.0541, 0.4528, -0.0928, -1.0035]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=-0.0260, right_joint_2=+0.1857, right_joint_3=-0.1286, right_joint_4=+0.0557, right_joint_5=+0.1339, right_joint_6=-0.0881, right_joint_7=-0.0076, left_joint_1=-0.2246, left_joint_2=+0.9772, left_joint_3=+1.2706, left_joint_4=-0.4648, left_joint_5=+0.3732, left_joint_6=+0.0430, left_joint_7=-2.0036
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.2510, -0.2054], right_joint_2=[-0.0380, 0.1620], right_joint_3=[-0.5900, -0.4174], right_joint_4=[-0.2558, -0.1777], right_joint_5=[0.1920, 0.3340], right_joint_6=[-0.6542, -0.5469], right_joint_7=[-1.0135, -0.9954], left_joint_1=[-0.6846, -0.4598], left_joint_2=[-0.1498, 0.8513], left_joint_3=[-0.6774, 0.6375], left_joint_4=[-0.0828, 0.4286], left_joint_5=[0.0662, 0.4528], left_joint_6=[-0.2221, -0.0214], left_joint_7=[-1.0175, 1.0104]
```

### 记录 10 | worker | 2026-05-12 19:32:44

- chunk_serial_before=`9`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1869`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.2228, 0.1385, -0.5823, -0.1867, 0.2962, -0.5708, -1.01, -0.5232, 0.074, -0.6379, 0.4287, 0.1436, -0.2058, 0.8407]
mid   = [-0.2075, 0.1219, -0.5615, -0.2088, 0.2784, -0.5574, -1.0003, -0.6325, 0.3047, 0.1347, -0.0053, 0.374, -0.0823, -1.0083]
last  = [-0.3048, -0.0528, -0.5069, -0.2053, 0.0819, -0.492, -1.0015, -0.6857, 1.0055, 0.8397, -0.0048, 0.7515, -0.097, 1.008]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=-0.0820, right_joint_2=-0.1913, right_joint_3=+0.0754, right_joint_4=-0.0186, right_joint_5=-0.2143, right_joint_6=+0.0788, right_joint_7=+0.0085, left_joint_1=-0.1625, left_joint_2=+0.9314, left_joint_3=+1.4776, left_joint_4=-0.4335, left_joint_5=+0.6079, left_joint_6=+0.1088, left_joint_7=+0.1674
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-0.3048, -0.2004], right_joint_2=[-0.0528, 0.1398], right_joint_3=[-0.5823, -0.5054], right_joint_4=[-0.2105, -0.1848], right_joint_5=[0.0819, 0.2962], right_joint_6=[-0.5790, -0.4909], right_joint_7=[-1.0118, -1.0000], left_joint_1=[-0.6897, -0.5232], left_joint_2=[0.0580, 1.0433], left_joint_3=[-0.6379, 0.8397], left_joint_4=[-0.0754, 0.4454], left_joint_5=[0.1436, 0.7924], left_joint_6=[-0.2113, -0.0543], left_joint_7=[-1.0124, 1.0080]
```

### 记录 11 | worker | 2026-05-12 19:32:45

- chunk_serial_before=`10`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1944`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.2131, 0.1312, -0.5725, -0.204, 0.2805, -0.557, -1.0038, -0.5625, 0.0839, -0.4222, 0.3014, 0.1922, -0.1457, -1.0064]
mid   = [-0.2746, 0.0466, -0.5487, -0.1692, 0.1317, -0.5016, -1.0061, -0.7247, 1.0433, 0.9406, -0.2342, 0.6567, -0.1429, 0.9335]
last  = [-1.1129, -0.8614, -0.873, -0.3949, -0.1536, -0.5767, -0.9987, -0.8344, 1.4179, 1.4523, -0.6642, 0.1074, 0.2129, -0.036]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=-0.8998, right_joint_2=-0.9927, right_joint_3=-0.3005, right_joint_4=-0.1909, right_joint_5=-0.4342, right_joint_6=-0.0198, right_joint_7=+0.0051, left_joint_1=-0.2719, left_joint_2=+1.3340, left_joint_3=+1.8745, left_joint_4=-0.9656, left_joint_5=-0.0849, left_joint_6=+0.3586, left_joint_7=+0.9703
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1169, -0.2118], right_joint_2=[-0.8714, 0.1346], right_joint_3=[-0.8730, -0.5409], right_joint_4=[-0.4120, -0.1690], right_joint_5=[-0.1600, 0.2805], right_joint_6=[-0.5991, -0.4598], right_joint_7=[-1.0085, -0.9869], left_joint_1=[-0.8344, -0.5625], left_joint_2=[0.0574, 1.4179], left_joint_3=[-0.4222, 1.4523], left_joint_4=[-0.6642, 0.3014], left_joint_5=[0.0904, 0.6647], left_joint_6=[-0.1865, 0.2197], left_joint_7=[-1.0091, 1.0016]
```

### 记录 12 | worker | 2026-05-12 19:32:46

- chunk_serial_before=`11`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1702`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.2121, 0.1187, -0.5466, -0.2055, 0.2255, -0.5348, -1.0069, -0.6959, 0.7688, 0.6016, -0.1712, 0.5067, -0.0703, -1.0012]
mid   = [-1.0883, -0.8158, -0.8141, -0.4383, -0.0437, -0.6591, -1.0029, -0.8625, 1.2913, 1.2929, -0.5847, 0.2818, 0.1818, 0.2325]
last  = [-1.137, -0.8682, -0.9099, -0.4108, -0.0926, -0.6747, -1.0002, -0.8858, 1.6622, 1.7643, -1.0285, 0.0052, 0.2975, -0.9894]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=-0.9249, right_joint_2=-0.9869, right_joint_3=-0.3633, right_joint_4=-0.2053, right_joint_5=-0.3181, right_joint_6=-0.1399, right_joint_7=+0.0066, left_joint_1=-0.1899, left_joint_2=+0.8934, left_joint_3=+1.1627, left_joint_4=-0.8574, left_joint_5=-0.5015, left_joint_6=+0.3678, left_joint_7=+0.0118
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1370, -0.2053], right_joint_2=[-0.8742, 0.1187], right_joint_3=[-0.9099, -0.5100], right_joint_4=[-0.4445, -0.1701], right_joint_5=[-0.0938, 0.2300], right_joint_6=[-0.6747, -0.4286], right_joint_7=[-1.0091, -0.9978], left_joint_1=[-0.8966, -0.6959], left_joint_2=[0.7688, 1.6722], left_joint_3=[0.6016, 1.7649], left_joint_4=[-1.0285, -0.1707], left_joint_5=[-0.0004, 0.6746], left_joint_6=[-0.1365, 0.3009], left_joint_7=[-1.0044, 1.0036]
```

### 记录 13 | worker | 2026-05-12 19:32:46

- chunk_serial_before=`12`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1828`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.6663, -0.5088, -0.5491, -0.3199, -0.0776, -0.5233, -1.0081, -0.7625, 0.9227, 0.8528, -0.1911, 0.5403, -0.0909, 0.8739]
mid   = [-1.2599, -0.8108, -0.9435, -0.4294, -0.101, -0.6992, -1.0015, -0.8759, 1.5974, 1.7737, -0.9235, 0.1331, 0.2145, -0.0243]
last  = [-1.1196, -0.7529, -1.2611, -0.1307, -0.9455, -0.2596, 0.9942, -0.8983, 1.449, 1.6905, -0.9286, 0.1712, 0.2077, -1.0053]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=-0.4534, right_joint_2=-0.2440, right_joint_3=-0.7120, right_joint_4=+0.1892, right_joint_5=-0.8680, right_joint_6=+0.2637, right_joint_7=+2.0023, left_joint_1=-0.1357, left_joint_2=+0.5264, left_joint_3=+0.8377, left_joint_4=-0.7375, left_joint_5=-0.3691, left_joint_6=+0.2986, left_joint_7=-1.8792
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3853, -0.6663], right_joint_2=[-1.0143, -0.5088], right_joint_3=[-1.2611, -0.5491], right_joint_4=[-0.5016, -0.1307], right_joint_5=[-0.9494, -0.0583], right_joint_6=[-0.7147, -0.2596], right_joint_7=[-1.0150, 1.0104], left_joint_1=[-0.8995, -0.7625], left_joint_2=[0.9227, 1.6383], left_joint_3=[0.8528, 1.8302], left_joint_4=[-0.9976, -0.1911], left_joint_5=[0.1017, 0.5403], left_joint_6=[-0.0909, 0.2393], left_joint_7=[-1.0078, 0.8739]
```

### 记录 14 | worker | 2026-05-12 19:32:47

- chunk_serial_before=`13`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1838`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1892, -0.7812, -0.8962, -0.4494, -0.083, -0.6975, -1.0012, -0.8513, 1.4002, 1.5058, -0.7784, 0.1361, 0.1977, 0.2241]
mid   = [-1.3444, -0.8272, -1.0404, -0.4308, -0.2144, -0.8115, -0.9659, -0.9581, 1.7994, 2.1331, -1.3115, -0.1293, 0.305, -0.6142]
last  = [-1.0105, -0.4426, -1.5608, 0.2709, -0.794, -0.0486, 1.0082, -0.9447, 1.3482, 1.6074, -0.8346, 0.0529, 0.1117, -1.0065]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.1787, right_joint_2=+0.3386, right_joint_3=-0.6646, right_joint_4=+0.7203, right_joint_5=-0.7110, right_joint_6=+0.6490, right_joint_7=+2.0095, left_joint_1=-0.0934, left_joint_2=-0.0521, left_joint_3=+0.1016, left_joint_4=-0.0563, left_joint_5=-0.0832, left_joint_6=-0.0860, left_joint_7=-1.2306
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3525, -1.0105], right_joint_2=[-0.8331, -0.4426], right_joint_3=[-1.5779, -0.8962], right_joint_4=[-0.4494, 0.2709], right_joint_5=[-1.0728, -0.0830], right_joint_6=[-0.8265, -0.0486], right_joint_7=[-1.0092, 1.0107], left_joint_1=[-0.9622, -0.8513], left_joint_2=[1.3482, 1.8236], left_joint_3=[1.5058, 2.1591], left_joint_4=[-1.3286, -0.7784], left_joint_5=[-0.1349, 0.1361], left_joint_6=[0.1117, 0.3115], left_joint_7=[-1.0122, 0.2267]
```

### 记录 15 | worker | 2026-05-12 19:32:48

- chunk_serial_before=`14`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.2010`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.3005, -0.8256, -0.9928, -0.4456, -0.1432, -0.7756, -0.9992, -0.9086, 1.6485, 1.8408, -1.1145, -0.0027, 0.2632, -0.9977]
mid   = [-1.4332, -0.9352, -1.1768, -0.4103, -0.3961, -0.891, -0.2964, -0.906, 1.94, 2.2366, -1.4754, -0.1264, 0.2615, -0.9983]
last  = [-1.149, -0.2749, -1.4577, 0.2304, -0.7839, -0.3009, 0.9385, -0.8445, 1.4777, 1.7086, -0.9775, 0.1703, 0.1253, -1.0061]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.1515, right_joint_2=+0.5507, right_joint_3=-0.4648, right_joint_4=+0.6760, right_joint_5=-0.6408, right_joint_6=+0.4747, right_joint_7=+1.9377, left_joint_1=+0.0640, left_joint_2=-0.1708, left_joint_3=-0.1322, left_joint_4=+0.1370, left_joint_5=+0.1729, left_joint_6=-0.1380, left_joint_7=-0.0083
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.4452, -1.1490], right_joint_2=[-0.9443, -0.2749], right_joint_3=[-1.4818, -0.9928], right_joint_4=[-0.4676, 0.2329], right_joint_5=[-0.8830, -0.1432], right_joint_6=[-0.9291, -0.2937], right_joint_7=[-1.0008, 0.9724], left_joint_1=[-0.9338, -0.8445], left_joint_2=[1.4777, 1.9645], left_joint_3=[1.7086, 2.2477], left_joint_4=[-1.4767, -0.9775], left_joint_5=[-0.1527, 0.1703], left_joint_6=[0.1253, 0.2706], left_joint_7=[-1.0160, -0.4829]
```

### 记录 16 | worker | 2026-05-12 19:32:49

- chunk_serial_before=`15`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1759`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.3839, -0.9583, -1.0815, -0.5007, -0.2397, -0.9017, -0.9636, -0.9187, 1.9421, 2.2179, -1.4301, -0.1196, 0.2641, -0.9997]
mid   = [-1.0741, -0.5182, -1.3367, 0.0992, -0.8054, -0.3047, 0.9931, -0.8871, 1.454, 1.7904, -1.0721, 0.1017, 0.1178, -0.9978]
last  = [-0.8611, -0.0185, -1.3162, 0.1408, -0.4921, -0.3803, 0.3753, -0.8823, 1.3127, 1.6242, -0.8566, 0.302, 0.0469, -0.9982]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5228, right_joint_2=+0.9398, right_joint_3=-0.2347, right_joint_4=+0.6415, right_joint_5=-0.2524, right_joint_6=+0.5214, right_joint_7=+1.3389, left_joint_1=+0.0364, left_joint_2=-0.6294, left_joint_3=-0.5937, left_joint_4=+0.5736, left_joint_5=+0.4216, left_joint_6=-0.2171, left_joint_7=+0.0015
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.4251, -0.8606], right_joint_2=[-1.0106, -0.0185], right_joint_3=[-1.3725, -1.0815], right_joint_4=[-0.5007, 0.2080], right_joint_5=[-0.9188, -0.2397], right_joint_6=[-0.9185, -0.2332], right_joint_7=[-0.9636, 0.9966], left_joint_1=[-0.9187, -0.8726], left_joint_2=[1.3054, 1.9530], left_joint_3=[1.6114, 2.2698], left_joint_4=[-1.4518, -0.8566], left_joint_5=[-0.1242, 0.3020], left_joint_6=[0.0469, 0.2641], left_joint_7=[-1.0112, -0.9933]
```

### 记录 17 | worker | 2026-05-12 19:32:50

- chunk_serial_before=`16`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1842`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2462, -0.8839, -1.3217, -0.1862, -0.8939, -0.5442, 0.9255, -0.8692, 1.7095, 2.1303, -1.3231, -0.039, 0.1856, -1.0015]
mid   = [-1.7087, -0.8711, -1.3379, -0.2246, -0.7907, -0.6928, 0.9775, -0.8629, 1.9258, 2.2849, -1.3822, -0.2014, 0.1428, -0.9962]
last  = [-0.8101, -0.1172, -1.2223, 0.0893, -0.4999, -0.4566, 0.3575, -0.8384, 1.1282, 1.3639, -0.899, 0.0441, 0.0137, -1.0037]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4361, right_joint_2=+0.7667, right_joint_3=+0.0994, right_joint_4=+0.2756, right_joint_5=+0.3940, right_joint_6=+0.0876, right_joint_7=-0.5680, left_joint_1=+0.0308, left_joint_2=-0.5813, left_joint_3=-0.7664, left_joint_4=+0.4241, left_joint_5=+0.0830, left_joint_6=-0.1719, left_joint_7=-0.0022
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.7101, -0.8101], right_joint_2=[-0.8839, -0.1172], right_joint_3=[-1.3698, -1.2223], right_joint_4=[-0.2246, 0.1415], right_joint_5=[-0.9789, -0.4999], right_joint_6=[-0.6997, -0.2834], right_joint_7=[0.3575, 1.0120], left_joint_1=[-0.8851, -0.8260], left_joint_2=[1.1282, 1.9258], left_joint_3=[1.3639, 2.2859], left_joint_4=[-1.3922, -0.8990], left_joint_5=[-0.2171, 0.0720], left_joint_6=[0.0137, 0.1856], left_joint_7=[-1.0118, -0.5344]
```

### 记录 18 | worker | 2026-05-12 19:32:50

- chunk_serial_before=`17`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1907`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2443, -0.6992, -1.3288, -0.0329, -0.7163, -0.5051, 0.9897, -0.868, 1.6944, 1.9888, -1.1783, -0.0292, 0.1135, -0.5287]
mid   = [-1.1911, -0.4946, -1.359, 0.0417, -0.6305, -0.4431, 0.9992, -0.852, 1.7852, 2.1584, -1.2918, -0.0196, 0.1464, -1.0039]
last  = [-0.7459, -0.0773, -1.1772, 0.0622, -0.3521, -0.4002, 0.24, -0.7811, 0.9214, 0.7895, -0.4964, 0.0958, -0.0215, -1.0126]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4984, right_joint_2=+0.6219, right_joint_3=+0.1517, right_joint_4=+0.0951, right_joint_5=+0.3643, right_joint_6=+0.1050, right_joint_7=-0.7497, left_joint_1=+0.0869, left_joint_2=-0.7729, left_joint_3=-1.1994, left_joint_4=+0.6818, left_joint_5=+0.1251, left_joint_6=-0.1350, left_joint_7=-0.4839
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.7133, -0.7459], right_joint_2=[-0.8080, -0.0773], right_joint_3=[-1.4121, -1.1772], right_joint_4=[-0.1448, 0.1187], right_joint_5=[-0.7820, -0.3521], right_joint_6=[-0.6803, -0.3758], right_joint_7=[0.1560, 1.0013], left_joint_1=[-0.8890, -0.7811], left_joint_2=[0.9214, 1.9241], left_joint_3=[0.7895, 2.2786], left_joint_4=[-1.3785, -0.4964], left_joint_5=[-0.1139, 0.1665], left_joint_6=[-0.0215, 0.1575], left_joint_7=[-1.0139, -0.5287]
```

### 记录 19 | worker | 2026-05-12 19:32:51

- chunk_serial_before=`18`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1780`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.4976, -0.7231, -1.3652, -0.0755, -0.7382, -0.5718, 1.0009, -0.8749, 1.8492, 2.2287, -1.3428, -0.0818, 0.1612, -0.9998]
mid   = [-1.1006, -0.6746, -1.3273, -0.0488, -0.6771, -0.3536, 0.9536, -0.8998, 1.6067, 1.9766, -1.2264, -0.1361, 0.1262, -1.0037]
last  = [-0.5596, -0.1753, -1.193, 0.1071, -0.3, -0.2505, 0.9671, -0.9027, 1.3195, 1.6166, -1.0309, -0.0298, 0.0246, -1.0009]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.9380, right_joint_2=+0.5477, right_joint_3=+0.1722, right_joint_4=+0.1826, right_joint_5=+0.4382, right_joint_6=+0.3213, right_joint_7=-0.0338, left_joint_1=-0.0279, left_joint_2=-0.5296, left_joint_3=-0.6121, left_joint_4=+0.3118, left_joint_5=+0.0520, left_joint_6=-0.1366, left_joint_7=-0.0010
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.4976, -0.5596], right_joint_2=[-0.7231, -0.1753], right_joint_3=[-1.4458, -1.1930], right_joint_4=[-0.0755, 0.1532], right_joint_5=[-0.7382, -0.3000], right_joint_6=[-0.5718, -0.1329], right_joint_7=[0.8310, 1.0045], left_joint_1=[-0.9156, -0.8749], left_joint_2=[1.3176, 1.8496], left_joint_3=[1.6140, 2.2459], left_joint_4=[-1.3728, -1.0309], left_joint_5=[-0.1423, -0.0298], left_joint_6=[0.0246, 0.1925], left_joint_7=[-1.0104, -0.9950]
```

### 记录 20 | worker | 2026-05-12 19:32:52

- chunk_serial_before=`19`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1817`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2606, -0.6864, -1.298, -0.0637, -0.5769, -0.4842, 1.0062, -0.8881, 1.8382, 2.2315, -1.328, -0.1388, 0.1742, -1.0068]
mid   = [-1.3665, -0.6977, -1.4283, -0.0299, -0.532, -0.3889, 0.9898, -0.9176, 1.8903, 2.3239, -1.4601, -0.2094, 0.2404, -1.0042]
last  = [-0.7258, -0.079, -1.2464, 0.048, -0.1694, -0.2709, 0.4243, -0.8009, 1.0397, 1.242, -0.8294, 0.0474, 0.0578, -1.0177]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5349, right_joint_2=+0.6074, right_joint_3=+0.0516, right_joint_4=+0.1117, right_joint_5=+0.4075, right_joint_6=+0.2133, right_joint_7=-0.5819, left_joint_1=+0.0872, left_joint_2=-0.7986, left_joint_3=-0.9895, left_joint_4=+0.4986, left_joint_5=+0.1861, left_joint_6=-0.1163, left_joint_7=-0.0108
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3684, -0.7258], right_joint_2=[-0.6977, -0.0790], right_joint_3=[-1.4350, -1.2377], right_joint_4=[-0.0637, 0.0480], right_joint_5=[-0.6293, -0.1694], right_joint_6=[-0.4842, -0.2679], right_joint_7=[0.4243, 1.0062], left_joint_1=[-0.9235, -0.8009], left_joint_2=[1.0397, 1.9066], left_joint_3=[1.2420, 2.3424], left_joint_4=[-1.4711, -0.8294], left_joint_5=[-0.2232, 0.0575], left_joint_6=[0.0578, 0.2404], left_joint_7=[-1.0177, -0.7133]
```

### 记录 21 | worker | 2026-05-12 19:32:53

- chunk_serial_before=`20`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1897`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1592, -0.6185, -1.3739, 0.0216, -0.5753, -0.3552, 0.9927, -0.9049, 1.6182, 1.9986, -1.229, -0.1121, 0.1749, -0.927]
mid   = [-1.1904, -0.7194, -1.3684, -0.0411, -0.5461, -0.4084, 1.0034, -0.9012, 1.7987, 2.1809, -1.3658, -0.2224, 0.2532, -1.0054]
last  = [-0.6281, -0.2082, -1.1582, -0.0923, -0.074, -0.3963, 0.0726, -0.7752, 0.7839, 0.704, -0.5283, 0.1365, -0.0251, -1.0084]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5311, right_joint_2=+0.4103, right_joint_3=+0.2157, right_joint_4=-0.1139, right_joint_5=+0.5013, right_joint_6=-0.0411, right_joint_7=-0.9200, left_joint_1=+0.1296, left_joint_2=-0.8342, left_joint_3=-1.2947, left_joint_4=+0.7008, left_joint_5=+0.2487, left_joint_6=-0.1999, left_joint_7=-0.0814
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3717, -0.6050], right_joint_2=[-0.7518, -0.2082], right_joint_3=[-1.4197, -1.1582], right_joint_4=[-0.0964, 0.0221], right_joint_5=[-0.5828, -0.0740], right_joint_6=[-0.4371, -0.3552], right_joint_7=[0.0726, 1.0078], left_joint_1=[-0.9182, -0.7752], left_joint_2=[0.7839, 1.9332], left_joint_3=[0.7040, 2.3677], left_joint_4=[-1.4487, -0.5283], left_joint_5=[-0.2451, 0.1365], left_joint_6=[-0.0251, 0.2637], left_joint_7=[-1.0137, 0.0364]
```

### 记录 22 | worker | 2026-05-12 19:32:54

- chunk_serial_before=`21`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1762`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.28, -0.7333, -1.3492, -0.0271, -0.5483, -0.4013, 0.9942, -0.8975, 1.8605, 2.2581, -1.4072, -0.2317, 0.2482, -0.386]
mid   = [-1.1839, -0.67, -1.3657, -0.0243, -0.4875, -0.4314, 0.9941, -0.8871, 1.6502, 2.043, -1.2799, -0.1529, 0.22, -1.0069]
last  = [-0.6413, -0.1825, -1.3271, 0.228, -0.2975, -0.1638, 0.9425, -0.8712, 1.0471, 1.1163, -0.6315, 0.0524, 0.0676, -1.0091]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.6388, right_joint_2=+0.5508, right_joint_3=+0.0221, right_joint_4=+0.2551, right_joint_5=+0.2508, right_joint_6=+0.2375, right_joint_7=-0.0517, left_joint_1=+0.0263, left_joint_2=-0.8134, left_joint_3=-1.1418, left_joint_4=+0.7757, left_joint_5=+0.2841, left_joint_6=-0.1806, left_joint_7=-0.6231
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2801, -0.6413], right_joint_2=[-0.7333, -0.1825], right_joint_3=[-1.4090, -1.3271], right_joint_4=[-0.0480, 0.2280], right_joint_5=[-0.5572, -0.2975], right_joint_6=[-0.4537, -0.1586], right_joint_7=[0.8237, 1.0019], left_joint_1=[-0.9008, -0.8601], left_joint_2=[1.0471, 1.8972], left_joint_3=[1.1094, 2.2818], left_joint_4=[-1.4307, -0.6315], left_joint_5=[-0.2353, 0.0659], left_joint_6=[0.0596, 0.2672], left_joint_7=[-1.0182, -0.3860]
```

### 记录 23 | worker | 2026-05-12 19:32:54

- chunk_serial_before=`22`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1856`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2314, -0.7113, -1.335, -0.056, -0.4789, -0.4363, 0.9766, -0.8613, 1.7796, 2.1715, -1.3458, -0.1644, 0.2222, -1.0041]
mid   = [-1.17, -0.729, -1.3817, -0.0366, -0.4469, -0.3719, 0.9999, -0.84, 1.7264, 2.0603, -1.2464, -0.2117, 0.1562, -1.0031]
last  = [-0.474, -0.2406, -1.28, 0.1977, -0.0743, -0.1285, 0.9654, -0.854, 1.3519, 1.6744, -0.9249, -0.057, 0.0411, -1.0088]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.7574, right_joint_2=+0.4708, right_joint_3=+0.0551, right_joint_4=+0.2537, right_joint_5=+0.4046, right_joint_6=+0.3078, right_joint_7=-0.0113, left_joint_1=+0.0073, left_joint_2=-0.4278, left_joint_3=-0.4971, left_joint_4=+0.4209, left_joint_5=+0.1074, left_joint_6=-0.1812, left_joint_7=-0.0047
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2370, -0.4740], right_joint_2=[-0.7434, -0.2406], right_joint_3=[-1.4275, -1.2800], right_joint_4=[-0.0560, 0.2302], right_joint_5=[-0.4792, -0.0743], right_joint_6=[-0.4363, -0.1079], right_joint_7=[0.9084, 1.0067], left_joint_1=[-0.8745, -0.8385], left_joint_2=[1.3519, 1.7796], left_joint_3=[1.6744, 2.1715], left_joint_4=[-1.3458, -0.9249], left_joint_5=[-0.2145, -0.0570], left_joint_6=[0.0405, 0.2222], left_joint_7=[-1.0108, -1.0004]
```

### 记录 24 | worker | 2026-05-12 19:32:55

- chunk_serial_before=`23`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1801`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.167, -0.7242, -1.3833, -0.013, -0.4605, -0.37, 0.9986, -0.8656, 1.6535, 1.9475, -1.1973, -0.1406, 0.1748, -1.0091]
mid   = [-1.1339, -0.6825, -1.4183, 0.016, -0.4407, -0.3773, 0.9894, -0.8579, 1.6393, 1.9172, -1.1956, -0.2272, 0.2074, -1.0009]
last  = [-0.5906, -0.156, -1.3123, 0.1066, -0.2109, -0.4075, 0.4073, -0.8554, 0.8573, 0.884, -0.6393, -0.0766, 0.0055, -1.0098]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5764, right_joint_2=+0.5682, right_joint_3=+0.0710, right_joint_4=+0.1196, right_joint_5=+0.2496, right_joint_6=-0.0375, right_joint_7=-0.5914, left_joint_1=+0.0102, left_joint_2=-0.7962, left_joint_3=-1.0636, left_joint_4=+0.5580, left_joint_5=+0.0640, left_joint_6=-0.1693, left_joint_7=-0.0007
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1879, -0.5906], right_joint_2=[-0.7571, -0.1560], right_joint_3=[-1.4346, -1.3123], right_joint_4=[-0.0265, 0.1440], right_joint_5=[-0.4605, -0.1977], right_joint_6=[-0.4075, -0.3389], right_joint_7=[-0.2674, 1.0106], left_joint_1=[-0.8905, -0.8532], left_joint_2=[0.8573, 1.7298], left_joint_3=[0.8840, 2.0188], left_joint_4=[-1.2388, -0.6393], left_joint_5=[-0.2303, -0.0766], left_joint_6=[0.0055, 0.2138], left_joint_7=[-1.0098, -0.5240]
```

### 记录 25 | worker | 2026-05-12 19:32:56

- chunk_serial_before=`24`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1850`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.0486, -0.6883, -1.3492, 0.0304, -0.4419, -0.3537, 0.9947, -0.8451, 1.6644, 1.9473, -1.1755, -0.1552, 0.1911, -0.9732]
mid   = [-1.032, -0.6001, -1.4359, 0.056, -0.3213, -0.3997, 0.8974, -0.8494, 1.5958, 1.8953, -1.1729, -0.1268, 0.2036, -0.9996]
last  = [-0.4418, -0.1306, -1.283, 0.059, 0.0515, -0.3041, 0.8929, -0.831, 0.9178, 0.9501, -0.6277, -0.0817, -0.0192, -1.0058]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.6068, right_joint_2=+0.5577, right_joint_3=+0.0663, right_joint_4=+0.0286, right_joint_5=+0.4934, right_joint_6=+0.0496, right_joint_7=-0.1018, left_joint_1=+0.0140, left_joint_2=-0.7465, left_joint_3=-0.9972, left_joint_4=+0.5479, left_joint_5=+0.0735, left_joint_6=-0.2103, left_joint_7=-0.0326
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1516, -0.4418], right_joint_2=[-0.7177, -0.1306], right_joint_3=[-1.4440, -1.2830], right_joint_4=[0.0267, 0.1134], right_joint_5=[-0.4464, 0.0515], right_joint_6=[-0.4203, -0.3041], right_joint_7=[0.8476, 0.9983], left_joint_1=[-0.8527, -0.8294], left_joint_2=[0.9178, 1.6811], left_joint_3=[0.9501, 1.9662], left_joint_4=[-1.2530, -0.6277], left_joint_5=[-0.1733, -0.0320], left_joint_6=[-0.0192, 0.2259], left_joint_7=[-1.0058, -0.9732]
```

### 记录 26 | worker | 2026-05-12 19:32:57

- chunk_serial_before=`25`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1712`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.0796, -0.6694, -1.3673, 0.0416, -0.4084, -0.3804, 0.9821, -0.8326, 1.6236, 1.9562, -1.2328, -0.1608, 0.218, -0.9982]
mid   = [-1.0455, -0.6266, -1.4189, 0.0852, -0.3232, -0.3003, 0.9914, -0.8221, 1.6719, 1.9419, -1.2163, -0.1689, 0.2065, -1.0051]
last  = [-0.5355, -0.0855, -1.1854, 0.082, -0.1273, -0.2524, 0.0007, -0.7844, 1.2015, 1.3505, -0.8888, -0.1394, 0.0882, -1.0093]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5441, right_joint_2=+0.5839, right_joint_3=+0.1819, right_joint_4=+0.0404, right_joint_5=+0.2811, right_joint_6=+0.1280, right_joint_7=-0.9815, left_joint_1=+0.0482, left_joint_2=-0.4221, left_joint_3=-0.6056, left_joint_4=+0.3440, left_joint_5=+0.0214, left_joint_6=-0.1299, left_joint_7=-0.0111
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.0796, -0.5206], right_joint_2=[-0.6694, -0.0855], right_joint_3=[-1.4275, -1.1854], right_joint_4=[0.0416, 0.1433], right_joint_5=[-0.4084, -0.1190], right_joint_6=[-0.3804, -0.1728], right_joint_7=[0.0007, 0.9917], left_joint_1=[-0.8408, -0.7844], left_joint_2=[1.2015, 1.6719], left_joint_3=[1.3505, 1.9641], left_joint_4=[-1.2372, -0.8888], left_joint_5=[-0.1756, -0.1099], left_joint_6=[0.0882, 0.2231], left_joint_7=[-1.0111, -0.9080]
```

### 记录 27 | worker | 2026-05-12 19:32:58

- chunk_serial_before=`26`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1717`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.0336, -0.6429, -1.3587, 0.0561, -0.3186, -0.3522, 0.9753, -0.8218, 1.6139, 1.8973, -1.1621, -0.1357, 0.1982, -0.9967]
mid   = [-1.123, -0.4455, -1.3525, 0.0622, -0.2682, -0.4138, 0.8226, -0.8306, 1.5876, 1.834, -1.0933, -0.1777, 0.1731, -1.0023]
last  = [-0.7074, 0.0455, -1.0658, -0.0044, -0.1161, -0.4364, 0.0378, -0.6648, 0.8951, 0.7924, -0.484, -0.114, -0.0495, -1.0193]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.3262, right_joint_2=+0.6884, right_joint_3=+0.2929, right_joint_4=-0.0605, right_joint_5=+0.2026, right_joint_6=-0.0842, right_joint_7=-0.9375, left_joint_1=+0.1570, left_joint_2=-0.7188, left_joint_3=-1.1049, left_joint_4=+0.6781, left_joint_5=+0.0218, left_joint_6=-0.2477, left_joint_7=-0.0226
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1283, -0.7074], right_joint_2=[-0.6450, 0.0455], right_joint_3=[-1.3909, -1.0658], right_joint_4=[-0.0044, 0.1108], right_joint_5=[-0.3187, -0.1161], right_joint_6=[-0.4364, -0.3390], right_joint_7=[0.0378, 0.9965], left_joint_1=[-0.8369, -0.6648], left_joint_2=[0.8951, 1.7150], left_joint_3=[0.7924, 1.9954], left_joint_4=[-1.2139, -0.4840], left_joint_5=[-0.1797, -0.0061], left_joint_6=[-0.0495, 0.2013], left_joint_7=[-1.0193, -0.9805]
```

### 记录 28 | worker | 2026-05-12 19:32:59

- chunk_serial_before=`27`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1801`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.0397, -0.5105, -1.3119, 0.1024, -0.2963, -0.3666, 0.9883, -0.8149, 1.6028, 1.8989, -1.1346, -0.1658, 0.1881, -1.0008]
mid   = [-1.1616, -0.4326, -1.308, 0.0425, -0.2682, -0.4945, 0.9021, -0.7844, 1.6012, 1.7448, -1.0645, -0.2002, 0.1891, -0.9783]
last  = [-0.5235, -0.0172, -1.1925, 0.0567, 0.0168, -0.4846, 0.1755, -0.712, 0.7748, 0.6033, -0.424, -0.0332, -0.0753, -1.0119]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5163, right_joint_2=+0.4933, right_joint_3=+0.1194, right_joint_4=-0.0457, right_joint_5=+0.3131, right_joint_6=-0.1180, right_joint_7=-0.8127, left_joint_1=+0.1029, left_joint_2=-0.8280, left_joint_3=-1.2957, left_joint_4=+0.7105, left_joint_5=+0.1326, left_joint_6=-0.2634, left_joint_7=-0.0111
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1616, -0.5233], right_joint_2=[-0.5105, -0.0172], right_joint_3=[-1.3354, -1.1925], right_joint_4=[-0.0054, 0.1044], right_joint_5=[-0.2993, 0.0352], right_joint_6=[-0.5073, -0.3666], right_joint_7=[0.1334, 0.9883], left_joint_1=[-0.8207, -0.7120], left_joint_2=[0.7748, 1.6912], left_joint_3=[0.6033, 1.9283], left_joint_4=[-1.1408, -0.4240], left_joint_5=[-0.2063, -0.0317], left_joint_6=[-0.0753, 0.2153], left_joint_7=[-1.0173, -0.4941]
```

### 记录 29 | worker | 2026-05-12 19:32:59

- chunk_serial_before=`28`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1819`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1048, -0.4383, -1.3026, 0.0684, -0.3075, -0.475, 0.9774, -0.798, 1.6279, 1.8722, -1.1011, -0.1646, 0.2088, -0.6783]
mid   = [-0.8575, -0.294, -1.2859, 0.0071, -0.0974, -0.4794, 0.7032, -0.7934, 1.4905, 1.6039, -0.8235, 0.0648, 0.1737, -1.0078]
last  = [-0.5481, -0.019, -1.0505, 0.003, -0.0206, -0.3681, 0.3072, -0.7412, 0.8214, 0.4688, -0.1883, -0.0065, -0.1214, -1.0147]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5567, right_joint_2=+0.4193, right_joint_3=+0.2521, right_joint_4=-0.0654, right_joint_5=+0.2869, right_joint_6=+0.1069, right_joint_7=-0.6702, left_joint_1=+0.0568, left_joint_2=-0.8065, left_joint_3=-1.4033, left_joint_4=+0.9128, left_joint_5=+0.1581, left_joint_6=-0.3302, left_joint_7=-0.3363
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2174, -0.5468], right_joint_2=[-0.4658, 0.0015], right_joint_3=[-1.3232, -1.0505], right_joint_4=[-0.0082, 0.0727], right_joint_5=[-0.3075, -0.0184], right_joint_6=[-0.5454, -0.3680], right_joint_7=[0.0346, 0.9866], left_joint_1=[-0.8069, -0.7167], left_joint_2=[0.8166, 1.6279], left_joint_3=[0.4688, 1.8722], left_joint_4=[-1.1011, -0.1883], left_joint_5=[-0.1646, 0.0817], left_joint_6=[-0.1214, 0.2088], left_joint_7=[-1.0187, -0.4025]
```

### 记录 30 | worker | 2026-05-12 19:33:00

- chunk_serial_before=`29`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1925`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.164, -0.4541, -1.2941, 0.009, -0.2646, -0.5366, 0.9832, -0.8021, 1.5652, 1.6959, -0.9121, -0.0351, 0.1992, -1.0023]
mid   = [-1.2183, -0.4854, -1.2066, -0.1561, -0.2309, -0.5666, 0.9008, -0.8326, 1.398, 1.4844, -0.809, 0.0023, 0.1609, -1.0068]
last  = [-0.6672, -0.1162, -1.2788, 0.0227, -0.1827, -0.3109, 0.211, -0.7939, 1.0362, 0.9536, -0.5313, 0.0776, 0.0322, -1.0098]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4969, right_joint_2=+0.3379, right_joint_3=+0.0153, right_joint_4=+0.0137, right_joint_5=+0.0819, right_joint_6=+0.2256, right_joint_7=-0.7722, left_joint_1=+0.0083, left_joint_2=-0.5289, left_joint_3=-0.7423, left_joint_4=+0.3808, left_joint_5=+0.1127, left_joint_6=-0.1670, left_joint_7=-0.0075
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2274, -0.6310], right_joint_2=[-0.5755, -0.1162], right_joint_3=[-1.3126, -1.1730], right_joint_4=[-0.1561, 0.0701], right_joint_5=[-0.3154, -0.1140], right_joint_6=[-0.5769, -0.2464], right_joint_7=[0.1716, 0.9951], left_joint_1=[-0.8326, -0.7915], left_joint_2=[1.0362, 1.5652], left_joint_3=[0.9536, 1.6959], left_joint_4=[-0.9121, -0.5313], left_joint_5=[-0.0351, 0.0776], left_joint_6=[0.0322, 0.1992], left_joint_7=[-1.0102, -0.9966]
```

### 记录 31 | worker | 2026-05-12 19:33:01

- chunk_serial_before=`30`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1903`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-0.9115, -0.2213, -1.1749, 0.0251, -0.1481, -0.4801, 0.2881, -0.8035, 1.347, 1.4727, -0.7825, 0.0395, 0.1573, -0.997]
mid   = [-0.9821, -0.4177, -1.1513, -0.162, -0.0429, -0.6151, 0.2859, -0.7997, 1.4313, 1.404, -0.7381, -0.0178, 0.1816, -1.0015]
last  = [-0.7937, -0.0704, -1.0495, -0.1063, -0.0342, -0.6342, 0.1572, -0.819, 1.074, 0.6127, -0.2496, -0.158, 0.0954, -1.0016]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.1178, right_joint_2=+0.1509, right_joint_3=+0.1254, right_joint_4=-0.1314, right_joint_5=+0.1139, right_joint_6=-0.1541, right_joint_7=-0.1309, left_joint_1=-0.0155, left_joint_2=-0.2730, left_joint_3=-0.8599, left_joint_4=+0.5329, left_joint_5=-0.1975, left_joint_6=-0.0619, left_joint_7=-0.0046
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2148, -0.7937], right_joint_2=[-0.5335, -0.0704], right_joint_3=[-1.2212, -1.0495], right_joint_4=[-0.1691, 0.0251], right_joint_5=[-0.2247, -0.0272], right_joint_6=[-0.6452, -0.4801], right_joint_7=[0.1502, 0.8226], left_joint_1=[-0.8206, -0.7825], left_joint_2=[0.9511, 1.4814], left_joint_3=[0.6032, 1.4759], left_joint_4=[-0.7839, -0.2472], left_joint_5=[-0.2089, 0.0395], left_joint_6=[0.0954, 0.1841], left_joint_7=[-1.0054, -0.8174]
```

### 记录 32 | worker | 2026-05-12 19:33:02

- chunk_serial_before=`31`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1876`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.0789, -0.5182, -1.1783, -0.1519, -0.1599, -0.5971, 0.6891, -0.8093, 1.4459, 1.4642, -0.7571, -0.0135, 0.1804, -0.8935]
mid   = [-1.2023, -0.5918, -1.2688, -0.152, -0.1514, -0.5973, 0.4775, -0.9124, 1.6492, 1.6821, -1.0176, -0.2132, 0.2194, -0.9943]
last  = [-0.7977, -0.3417, -1.2216, 0.0543, -0.4176, -0.1907, 0.8784, -0.878, 1.468, 1.7081, -0.9258, -0.0313, 0.1381, -1.0079]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.2812, right_joint_2=+0.1766, right_joint_3=-0.0434, right_joint_4=+0.2063, right_joint_5=-0.2577, right_joint_6=+0.4064, right_joint_7=+0.1893, left_joint_1=-0.0687, left_joint_2=+0.0222, left_joint_3=+0.2439, left_joint_4=-0.1688, left_joint_5=-0.0178, left_joint_6=-0.0422, left_joint_7=-0.1145
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2478, -0.7977], right_joint_2=[-0.8134, -0.3417], right_joint_3=[-1.4838, -1.1783], right_joint_4=[-0.1582, 0.0639], right_joint_5=[-0.5970, -0.0946], right_joint_6=[-0.5973, -0.1820], right_joint_7=[0.3632, 0.9942], left_joint_1=[-0.9161, -0.8038], left_joint_2=[1.3343, 1.8414], left_joint_3=[1.3297, 2.0872], left_joint_4=[-1.3331, -0.6933], left_joint_5=[-0.2465, 0.0022], left_joint_6=[0.1381, 0.2739], left_joint_7=[-1.0152, -0.2504]
```

### 记录 33 | worker | 2026-05-12 19:33:03

- chunk_serial_before=`32`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1877`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.089, -0.5189, -1.169, -0.147, -0.1299, -0.579, 0.3586, -0.8491, 1.3154, 1.345, -0.7008, -0.0491, 0.1719, -0.6092]
mid   = [-1.2463, -0.6063, -1.2839, -0.1147, -0.185, -0.5678, 0.4126, -0.8904, 1.8716, 2.0749, -1.1832, -0.2046, 0.3541, -0.5266]
last  = [-0.9442, -0.3171, -1.3895, 0.1996, -0.4819, -0.2312, 0.9667, -0.8537, 1.2626, 1.2995, -0.49, 0.0861, 0.0659, -1.0052]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.1448, right_joint_2=+0.2018, right_joint_3=-0.2205, right_joint_4=+0.3466, right_joint_5=-0.3520, right_joint_6=+0.3479, right_joint_7=+0.6081, left_joint_1=-0.0046, left_joint_2=-0.0529, left_joint_3=-0.0455, left_joint_4=+0.2108, left_joint_5=+0.1351, left_joint_6=-0.1060, left_joint_7=-0.3960
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2653, -0.9442], right_joint_2=[-0.7580, -0.3171], right_joint_3=[-1.4737, -1.1690], right_joint_4=[-0.1470, 0.1996], right_joint_5=[-0.5276, -0.1299], right_joint_6=[-0.5799, -0.2289], right_joint_7=[0.3586, 0.9917], left_joint_1=[-0.8977, -0.8491], left_joint_2=[1.2626, 1.9083], left_joint_3=[1.2995, 2.1539], left_joint_4=[-1.2107, -0.4900], left_joint_5=[-0.2107, 0.1093], left_joint_6=[0.0659, 0.3622], left_joint_7=[-1.0152, -0.1990]
```

### 记录 34 | worker | 2026-05-12 19:33:03

- chunk_serial_before=`33`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1873`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1922, -0.6153, -1.2324, -0.1334, -0.1885, -0.5824, 0.4528, -0.8894, 1.7572, 1.9978, -1.1639, -0.1959, 0.3271, -0.7257]
mid   = [-1.232, -0.6214, -1.2699, -0.1328, -0.2257, -0.5991, 0.9422, -0.8862, 1.796, 2.1398, -1.2707, -0.2267, 0.2715, -1.0072]
last  = [-0.7611, -0.3085, -1.3411, 0.1433, -0.3915, -0.1528, 0.8044, -0.8852, 1.2203, 1.4392, -0.7611, -0.1047, 0.1021, -1.0129]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4311, right_joint_2=+0.3068, right_joint_3=-0.1087, right_joint_4=+0.2767, right_joint_5=-0.2030, right_joint_6=+0.4296, right_joint_7=+0.3516, left_joint_1=+0.0042, left_joint_2=-0.5369, left_joint_3=-0.5587, left_joint_4=+0.4028, left_joint_5=+0.0912, left_joint_6=-0.2250, left_joint_7=-0.2872
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2679, -0.7611], right_joint_2=[-0.6361, -0.2878], right_joint_3=[-1.3987, -1.2324], right_joint_4=[-0.1402, 0.2237], right_joint_5=[-0.5546, -0.1885], right_joint_6=[-0.6123, -0.0684], right_joint_7=[0.4528, 1.0204], left_joint_1=[-0.8996, -0.8781], left_joint_2=[1.2203, 1.8832], left_joint_3=[1.4392, 2.1822], left_joint_4=[-1.3094, -0.7611], left_joint_5=[-0.2313, -0.1047], left_joint_6=[0.1021, 0.3273], left_joint_7=[-1.0182, -0.2691]
```

### 记录 35 | worker | 2026-05-12 19:33:04

- chunk_serial_before=`34`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1877`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2426, -0.652, -1.2782, -0.1351, -0.2184, -0.6038, 0.7341, -0.8804, 1.8658, 2.2027, -1.2765, -0.2103, 0.3194, -0.627]
mid   = [-1.1717, -0.6297, -1.3495, -0.02, -0.5776, -0.2284, 0.9025, -0.897, 1.5501, 1.9015, -1.125, -0.1733, 0.2687, -1.0024]
last  = [-0.6255, -0.278, -1.3094, 0.1827, -0.2974, 0.1148, 0.891, -0.8726, 1.2223, 1.4745, -0.8861, -0.0053, 0.1819, -1.0041]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.6171, right_joint_2=+0.3740, right_joint_3=-0.0313, right_joint_4=+0.3179, right_joint_5=-0.0789, right_joint_6=+0.7186, right_joint_7=+0.1569, left_joint_1=+0.0078, left_joint_2=-0.6435, left_joint_3=-0.7282, left_joint_4=+0.3904, left_joint_5=+0.2050, left_joint_6=-0.1375, left_joint_7=-0.3770
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2587, -0.6255], right_joint_2=[-0.6520, -0.2780], right_joint_3=[-1.4011, -1.2514], right_joint_4=[-0.1394, 0.1850], right_joint_5=[-0.5815, -0.2000], right_joint_6=[-0.6154, 0.1293], right_joint_7=[0.7341, 0.9796], left_joint_1=[-0.8975, -0.8726], left_joint_2=[1.2223, 1.8964], left_joint_3=[1.4745, 2.2317], left_joint_4=[-1.3046, -0.8861], left_joint_5=[-0.2774, -0.0053], left_joint_6=[0.1819, 0.3356], left_joint_7=[-1.0139, -0.6270]
```

### 记录 36 | worker | 2026-05-12 19:33:05

- chunk_serial_before=`35`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1773`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1652, -0.6092, -1.2601, -0.0911, -0.3826, -0.4285, 0.8791, -0.8942, 1.7272, 2.1108, -1.2027, -0.2357, 0.3138, -1.0086]
mid   = [-1.1593, -0.6061, -1.2798, -0.0682, -0.3641, -0.3661, 0.9725, -0.9025, 1.6963, 2.0862, -1.2565, -0.3035, 0.3378, -1.0035]
last  = [-0.5362, -0.1213, -1.3402, 0.0689, 0.0873, -0.2207, 0.0151, -0.9234, 1.3185, 1.6343, -0.9807, -0.2766, 0.2462, -0.9999]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.6290, right_joint_2=+0.4879, right_joint_3=-0.0801, right_joint_4=+0.1601, right_joint_5=+0.4699, right_joint_6=+0.2078, right_joint_7=-0.8640, left_joint_1=-0.0292, left_joint_2=-0.4088, left_joint_3=-0.4765, left_joint_4=+0.2220, left_joint_5=-0.0409, left_joint_6=-0.0677, left_joint_7=+0.0087
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2495, -0.5350], right_joint_2=[-0.6375, -0.1213], right_joint_3=[-1.3740, -1.2601], right_joint_4=[-0.0911, 0.0689], right_joint_5=[-0.4832, 0.0873], right_joint_6=[-0.4285, -0.2100], right_joint_7=[0.0151, 0.9880], left_joint_1=[-0.9300, -0.8813], left_joint_2=[1.3185, 1.7326], left_joint_3=[1.6343, 2.1118], left_joint_4=[-1.2684, -0.9807], left_joint_5=[-0.3407, -0.2099], left_joint_6=[0.2462, 0.3460], left_joint_7=[-1.0086, -0.8204]
```

### 记录 37 | worker | 2026-05-12 19:33:06

- chunk_serial_before=`36`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1761`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2332, -0.6236, -1.2743, -0.0737, -0.4176, -0.3497, 0.9777, -0.863, 1.6694, 2.0641, -1.2161, -0.2573, 0.3382, -0.9952]
mid   = [-1.2746, -0.6583, -1.3228, -0.0982, -0.3754, -0.3152, 1.0017, -0.9378, 1.7453, 2.0692, -1.2072, -0.3515, 0.3897, -0.996]
last  = [-0.6583, -0.3268, -1.256, -0.0003, -0.1165, -0.1986, 0.7603, -0.8179, 0.9183, 0.9007, -0.5035, -0.277, 0.1546, -1.0034]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5749, right_joint_2=+0.2968, right_joint_3=+0.0182, right_joint_4=+0.0734, right_joint_5=+0.3011, right_joint_6=+0.1511, right_joint_7=-0.2174, left_joint_1=+0.0452, left_joint_2=-0.7511, left_joint_3=-1.1635, left_joint_4=+0.7125, left_joint_5=-0.0198, left_joint_6=-0.1836, left_joint_7=-0.0082
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2901, -0.6583], right_joint_2=[-0.6624, -0.3268], right_joint_3=[-1.3442, -1.2560], right_joint_4=[-0.0982, 0.0334], right_joint_5=[-0.4176, -0.1165], right_joint_6=[-0.3530, -0.1966], right_joint_7=[0.7603, 1.0018], left_joint_1=[-0.9378, -0.8179], left_joint_2=[0.9183, 1.7473], left_joint_3=[0.9007, 2.1069], left_joint_4=[-1.2468, -0.5035], left_joint_5=[-0.3722, -0.2573], left_joint_6=[0.1546, 0.3897], left_joint_7=[-1.0098, -0.2763]
```

### 记录 38 | worker | 2026-05-12 19:33:07

- chunk_serial_before=`37`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1804`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.211, -0.6747, -1.3046, -0.0882, -0.3622, -0.3172, 0.999, -0.8972, 1.6315, 1.9641, -1.1607, -0.3439, 0.3733, -0.378]
mid   = [-1.3023, -0.6689, -1.3399, -0.0748, -0.4352, -0.36, 1.0034, -0.8821, 1.6167, 1.9597, -1.1395, -0.3258, 0.4036, -1.0026]
last  = [-0.8025, -0.3399, -1.3656, 0.0942, -0.2123, -0.1467, -0.0031, -0.9003, 1.3305, 1.5859, -0.8648, -0.2112, 0.233, -1.0025]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.4085, right_joint_2=+0.3348, right_joint_3=-0.0610, right_joint_4=+0.1823, right_joint_5=+0.1499, right_joint_6=+0.1704, right_joint_7=-1.0021, left_joint_1=-0.0031, left_joint_2=-0.3010, left_joint_3=-0.3782, left_joint_4=+0.2959, left_joint_5=+0.1327, left_joint_6=-0.1403, left_joint_7=-0.6245
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3142, -0.7709], right_joint_2=[-0.6889, -0.3399], right_joint_3=[-1.4348, -1.3046], right_joint_4=[-0.1016, 0.0979], right_joint_5=[-0.4643, -0.2123], right_joint_6=[-0.3834, -0.1266], right_joint_7=[-0.0031, 1.0125], left_joint_1=[-0.9057, -0.8770], left_joint_2=[1.3305, 1.7987], left_joint_3=[1.5760, 2.1341], left_joint_4=[-1.2282, -0.8648], left_joint_5=[-0.3712, -0.2036], left_joint_6=[0.2330, 0.4480], left_joint_7=[-1.0092, -0.2777]
```

### 记录 39 | worker | 2026-05-12 19:33:07

- chunk_serial_before=`38`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1830`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.3147, -0.7085, -1.3554, -0.1106, -0.4005, -0.366, 0.9981, -0.8775, 1.7814, 2.1576, -1.2444, -0.3382, 0.422, -1.0066]
mid   = [-1.2164, -0.6804, -1.4189, -0.046, -0.426, -0.2129, 0.9966, -0.9012, 1.6169, 1.9108, -1.1359, -0.3607, 0.3657, -1.0066]
last  = [-0.5458, -0.3339, -1.3734, 0.0856, 0.0123, -0.0864, 0.9774, -0.9059, 1.3707, 1.5708, -0.8863, -0.2114, 0.2706, -1.0076]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.7689, right_joint_2=+0.3746, right_joint_3=-0.0180, right_joint_4=+0.1962, right_joint_5=+0.4128, right_joint_6=+0.2796, right_joint_7=-0.0206, left_joint_1=-0.0284, left_joint_2=-0.4107, left_joint_3=-0.5868, left_joint_4=+0.3581, left_joint_5=+0.1268, left_joint_6=-0.1513, left_joint_7=-0.0009
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.3317, -0.5458], right_joint_2=[-0.7085, -0.3001], right_joint_3=[-1.5045, -1.3470], right_joint_4=[-0.1106, 0.1638], right_joint_5=[-0.4504, 0.0123], right_joint_6=[-0.3783, -0.0127], right_joint_7=[0.9125, 0.9998], left_joint_1=[-0.9134, -0.8775], left_joint_2=[1.3707, 1.7814], left_joint_3=[1.5708, 2.1576], left_joint_4=[-1.2444, -0.8834], left_joint_5=[-0.3674, -0.2114], left_joint_6=[0.2590, 0.4220], left_joint_7=[-1.0091, -0.9990]
```

### 记录 40 | worker | 2026-05-12 19:33:08

- chunk_serial_before=`39`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1785`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.2877, -0.6689, -1.3901, -0.0516, -0.4523, -0.2834, 0.9899, -0.8867, 1.6265, 1.9548, -1.1533, -0.3245, 0.3604, -1.0073]
mid   = [-1.1807, -0.7905, -1.5335, -0.0697, -0.3984, -0.2856, 0.9945, -0.9113, 1.6738, 1.9691, -1.2085, -0.324, 0.3612, -1.0003]
last  = [-0.3479, -0.1526, -1.3526, 0.1579, 0.097, 0.0094, -0.0716, -0.8976, 1.3014, 1.5932, -0.9886, -0.2405, 0.3016, -0.9914]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.9399, right_joint_2=+0.5163, right_joint_3=+0.0375, right_joint_4=+0.2095, right_joint_5=+0.5493, right_joint_6=+0.2929, right_joint_7=-1.0615, left_joint_1=-0.0109, left_joint_2=-0.3251, left_joint_3=-0.3615, left_joint_4=+0.1647, left_joint_5=+0.0841, left_joint_6=-0.0588, left_joint_7=+0.0159
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2877, -0.3479], right_joint_2=[-0.8222, -0.1526], right_joint_3=[-1.5601, -1.3526], right_joint_4=[-0.0697, 0.1579], right_joint_5=[-0.4523, 0.0970], right_joint_6=[-0.2920, 0.0145], right_joint_7=[-0.0716, 1.0123], left_joint_1=[-0.9151, -0.8867], left_joint_2=[1.3014, 1.7053], left_joint_3=[1.5932, 1.9815], left_joint_4=[-1.2155, -0.9886], left_joint_5=[-0.3679, -0.2296], left_joint_6=[0.2990, 0.3629], left_joint_7=[-1.0156, -0.8030]
```

### 记录 41 | worker | 2026-05-12 19:33:09

- chunk_serial_before=`40`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1814`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1943, -0.7693, -1.4956, -0.0483, -0.4043, -0.2632, 0.9975, -0.8827, 1.6416, 1.9492, -1.1934, -0.3627, 0.35, -0.9005]
mid   = [-1.1419, -0.7597, -1.4597, -0.0382, -0.3471, -0.2117, 1.0075, -0.8901, 1.5887, 1.9145, -1.1795, -0.2782, 0.3033, -1.0013]
last  = [-0.611, -0.087, -1.3589, 0.1363, 0.095, -0.1762, -0.1204, -0.9152, 1.2351, 1.5181, -0.879, -0.2179, 0.2032, -1.0039]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5833, right_joint_2=+0.6823, right_joint_3=+0.1367, right_joint_4=+0.1845, right_joint_5=+0.4994, right_joint_6=+0.0870, right_joint_7=-1.1179, left_joint_1=-0.0325, left_joint_2=-0.4065, left_joint_3=-0.4310, left_joint_4=+0.3144, left_joint_5=+0.1448, left_joint_6=-0.1468, left_joint_7=-0.1034
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1988, -0.5724], right_joint_2=[-0.8518, -0.0790], right_joint_3=[-1.5183, -1.3376], right_joint_4=[-0.0558, 0.1418], right_joint_5=[-0.4043, 0.1466], right_joint_6=[-0.2632, -0.1175], right_joint_7=[-0.1520, 1.0075], left_joint_1=[-0.9152, -0.8827], left_joint_2=[1.2351, 1.6742], left_joint_3=[1.5181, 1.9969], left_joint_4=[-1.2242, -0.8790], left_joint_5=[-0.3627, -0.2033], left_joint_6=[0.1956, 0.3528], left_joint_7=[-1.0120, -0.6297]
```

### 记录 42 | worker | 2026-05-12 19:33:10

- chunk_serial_before=`41`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1949`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1571, -0.868, -1.491, -0.0472, -0.3849, -0.2131, 1.0087, -0.8829, 1.6248, 1.9369, -1.1737, -0.2843, 0.3309, -0.6732]
mid   = [-1.1699, -0.837, -1.4727, -0.0317, -0.3003, -0.1699, 0.978, -0.8916, 1.7594, 2.0719, -1.3077, -0.3247, 0.2685, -0.4521]
last  = [-0.3938, -0.3643, -1.4944, 0.2394, 0.0915, 0.1344, 0.8337, -0.876, 1.0745, 1.2569, -0.7462, -0.1947, 0.1076, -1.0039]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.7633, right_joint_2=+0.5037, right_joint_3=-0.0033, right_joint_4=+0.2866, right_joint_5=+0.4764, right_joint_6=+0.3475, right_joint_7=-0.1750, left_joint_1=+0.0070, left_joint_2=-0.5503, left_joint_3=-0.6800, left_joint_4=+0.4276, left_joint_5=+0.0896, left_joint_6=-0.2234, left_joint_7=-0.3307
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2190, -0.3938], right_joint_2=[-0.8680, -0.3571], right_joint_3=[-1.5362, -1.4235], right_joint_4=[-0.0472, 0.2805], right_joint_5=[-0.3849, 0.0915], right_joint_6=[-0.2131, 0.1574], right_joint_7=[0.8337, 1.0087], left_joint_1=[-0.8980, -0.8752], left_joint_2=[1.0745, 1.7917], left_joint_3=[1.2569, 2.0897], left_joint_4=[-1.3205, -0.7462], left_joint_5=[-0.3738, -0.1833], left_joint_6=[0.1076, 0.3309], left_joint_7=[-1.0100, -0.3221]
```

### 记录 43 | worker | 2026-05-12 19:33:11

- chunk_serial_before=`42`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1819`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1198, -0.7932, -1.4398, -0.008, -0.2974, -0.182, 1.0032, -0.8688, 1.6765, 1.984, -1.1864, -0.2683, 0.28, -0.9602]
mid   = [-1.0749, -0.7511, -1.4314, 0.0303, -0.291, -0.146, 0.9988, -0.8897, 1.7196, 2.0051, -1.2398, -0.3559, 0.2192, -0.998]
last  = [-0.5843, -0.098, -1.4132, 0.3004, -0.1553, 0.0294, 0.2281, -0.914, 1.1005, 1.3235, -0.6415, -0.2218, 0.0338, -1.0092]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5355, right_joint_2=+0.6952, right_joint_3=+0.0266, right_joint_4=+0.3084, right_joint_5=+0.1421, right_joint_6=+0.2114, right_joint_7=-0.7751, left_joint_1=-0.0453, left_joint_2=-0.5759, left_joint_3=-0.6605, left_joint_4=+0.5449, left_joint_5=+0.0465, left_joint_6=-0.2462, left_joint_7=-0.0490
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.1866, -0.5843], right_joint_2=[-0.8381, -0.0980], right_joint_3=[-1.4680, -1.4132], right_joint_4=[-0.0080, 0.3025], right_joint_5=[-0.3505, -0.1553], right_joint_6=[-0.1821, 0.0302], right_joint_7=[0.2020, 1.0060], left_joint_1=[-0.9221, -0.8688], left_joint_2=[1.1005, 1.8038], left_joint_3=[1.3235, 2.0608], left_joint_4=[-1.2725, -0.6415], left_joint_5=[-0.3662, -0.2122], left_joint_6=[0.0338, 0.2800], left_joint_7=[-1.0122, -0.4417]
```

### 记录 44 | worker | 2026-05-12 19:33:11

- chunk_serial_before=`43`, idx_before=`16`, d_used=`4`, inference_delay=`4`, exec_horizon_kw=`34`
- predict_wall_s=`0.1911`
- prev_chunk_left_over: `yes`; shape=`[34, 14]`
- 首步 / 中步 / 末步（右7 + 左7）:
```text
first = [-1.1517, -0.8164, -1.4504, -0.0001, -0.2926, -0.1814, 1.0045, -0.8614, 1.7692, 2.0517, -1.2461, -0.3352, 0.2492, -1.005]
mid   = [-1.1818, -0.6424, -1.6168, 0.1502, -0.4112, -0.0291, 0.9866, -0.8896, 1.7174, 2.1709, -1.3427, -0.4123, 0.2836, -1.0033]
last  = [-0.6255, -0.2944, -1.4848, 0.2014, -0.0365, 0.1799, 0.9568, -0.9161, 1.1487, 1.4389, -0.8487, -0.2339, 0.1278, -0.9984]
```
- 每个关节的起止变化量 `last - first`:
```text
right_joint_1=+0.5262, right_joint_2=+0.5220, right_joint_3=-0.0344, right_joint_4=+0.2015, right_joint_5=+0.2561, right_joint_6=+0.3614, right_joint_7=-0.0477, left_joint_1=-0.0547, left_joint_2=-0.6205, left_joint_3=-0.6128, left_joint_4=+0.3974, left_joint_5=+0.1013, left_joint_6=-0.1213, left_joint_7=+0.0065
```
- 每个关节在本 chunk 内的范围 `[min, max]`:
```text
right_joint_1=[-1.2605, -0.5858], right_joint_2=[-0.8164, -0.2676], right_joint_3=[-1.6816, -1.4504], right_joint_4=[-0.0001, 0.4000], right_joint_5=[-0.4116, -0.0343], right_joint_6=[-0.1814, 0.3848], right_joint_7=[0.9419, 1.0047], left_joint_1=[-0.9257, -0.8614], left_joint_2=[1.1487, 1.7790], left_joint_3=[1.4389, 2.2109], left_joint_4=[-1.3877, -0.8487], left_joint_5=[-0.4179, -0.2323], left_joint_6=[0.1217, 0.3006], left_joint_7=[-1.0050, -0.9929]
```

