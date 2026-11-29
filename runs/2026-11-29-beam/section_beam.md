# Beam=5 解码对比（greedy vs beam search）

## 1. 结论先行

- 样本量：500 个真实评测窗口（test_id=250, test_ood=250），beam 宽度 5，续写长度 5 token。
- 序列平均联合对数似然：greedy -8.8596，beam=5 -7.5473，差值（beam−greedy）1.3123，95% bootstrap 区间 [1.1734, 1.4539]。
- 逐词完全一致率 0.26，首词一致率 0.598，前三词一致率 0.322。
- Teacher-forced 对照：greedy 平均命中 0.546 token，beam 平均命中 0.53 token，差值 -0.016。
- 多步“拉回”案例（首步 p(w1)>p(w2)，但以 w2 开头的路径联合似然高于贪婪路径）：122 个。

## 2. 必须明确的技术前提

本模型是单向因果语言模型。对**单个下一个词**，beam=5 与 greedy 读取的是同一个模型分布，beam 的种子 top-1 按构造就是 argmax；本批数据上二者首词一致率为 1.0（500/500）。beam **不会看到未来**，也不改变模型分布，只是在多步路径空间上搜索得更彻底。两者只可能在第二步及以后出现分歧；所谓“把词 2 拉回”只能发生在多步续写层面：某个首步概率较低的前缀，其整条序列的联合似然高于贪婪路径。

### copy 机制在解码时的处理

模型前向返回的已经是混合后的最终分布 `log p_next = log(p_gen · p_vocab + (1 − p_gen) · p_copy)`，greedy 与 beam 都直接在该最终分布上选 token。copy 头只在当前滑动窗口已有的词表 id 之间重新分配概率质量，不会在解码时引入词表外 id；随着窗口滑动，已生成的续写 token 进入窗口，后续步也可成为 copy 来源。

特殊 token 处理：解码每一步屏蔽 ['<pad>', '<unk>']；词表中存在 EOS/句末标记：否。本词表无独立 `</s>`，停止条件由 `max_new` 长度控制。

## 3. 对数似然对比（sum 归一化，主设置）

| 指标 | greedy | beam=5 | 差值（beam−greedy） |
| --- | ---: | ---: | ---: |
| 平均联合对数似然 | -8.8596 | -7.5473 | 1.3123 |
| 平均每 token 对数似然 | -1.7719 | -1.5095 | — |

配对 bootstrap（1000 次重采样，seed=20261129）：均值 1.3123，标准误 0.0676，95% 区间 [1.1734, 1.4539]。
beam 获胜路径联合似然高于贪婪路径的 prompt 数：417/500。

注意：联合对数似然更高只是 beam 所优化目标的结果，不代表文本更贴合真实续写；是否更接近真实后续以第 5 节 teacher-forced 对照为准。

## 4. 一致率（beam 各归一化 vs greedy）

| 归一化 | 完全一致 | 首词一致 | 前三词一致 |
| --- | ---: | ---: | ---: |
| sum | 0.26 | 0.598 | 0.322 |
| mean | 0.26 | 0.598 | 0.322 |
| gnmt | 0.26 | 0.598 | 0.322 |

不同归一化选出的 beam 获胜序列互不相同的 prompt 数：0（占比 0.0），GNMT alpha=0.6。

本实验所有续写被强制截到同一 `max_new` 长度，且词表无 EOS 标记，各候选在每一步长度都相同；此时平均对数似然是 sum 的严格单调变换，GNMT 长度惩罚同理，三者在每一步给出相同排序，因此获胜序列差异在本设置下结构性为零。归一化只有在可变长输出（EOS 停止）或候选长度不等时才会改变 beam 选择。

## 5. Teacher-forced 真实续写对照

以评测窗口真实后续 5 个 token 为参照，位置对齐计数：greedy 平均命中 0.546（命中率 0.1092），beam 平均命中 0.53（命中率 0.106），差值 -0.016，95% 区间 [-0.07, 0.036]。

## 6. 对照：max_new=10

- 样本 500；greedy 平均联合对数似然 -17.2091，beam -14.2729，差值 2.9362。
- 一致率：完全 0.152，首词 0.594，前三词 0.328。
- Teacher 命中：greedy 0.84，beam 0.842。

## 7. 案例明细

筛选规则：首步 p(w1) > p(w2)，且以 w2 开头的最佳 beam 路径联合对数似然高于以 w1 开头的贪婪路径。共 122 个真实案例，全部来自 checkpoint 实际解码，无构造数据。

| # | split | prompt | w1 (p) | w2 (p) | greedy 序列 (LL) | w2 最佳序列 (LL) | ΔLL |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| 1 | test_id | in those hours of separation that must sometimes… | she (0.2079) | he (0.166) | she had been in the (-10.0041) | he had done it , (-8.9865) | 1.0176 |
| 2 | test_id | that must sometimes occur . in the absence of ja… | was (0.1553) | , (0.1004) | was not in the least (-9.2793) | , who had not been (-8.7324) | 0.5469 |
| 3 | test_id | must sometimes occur . in the absence of jane , … | began (0.059) | said (0.0403) | began to think it was (-9.2217) | said , - - " (-5.6311) | 3.5906 |
| 4 | test_id | occur . in the absence of jane , he always attac… | conversation (0.0419) | opportunity (0.0296) | conversation . " i am (-9.3156) | opportunity of saying , " (-6.975) | 2.3406 |
| 5 | test_id | . in the absence of jane , he always attached hi… | , (0.0193) | surprise (0.0163) | , and was not at (-14.2711) | surprise . " i am (-9.7776) | 4.4934 |
| 6 | test_id | he always attached himself to elizabeth for the … | been (0.1335) | not (0.0963) | been very glad to see (-8.7373) | not been here , " (-8.5952) | 0.1421 |
| 7 | test_id | attached himself to elizabeth for the pleasure o… | a (0.1127) | very (0.0567) | a good deal of good (-9.487) | very happy , " said (-6.8531) | 2.6339 |
| 8 | test_id | the pleasure of talking of her ; and when bingle… | jane (0.158) | miss (0.1266) | jane , " that he (-5.1225) | miss bingley , " that (-5.1094) | 0.013 |
| 9 | test_id | bingley was gone , jane constantly sought the sa… | that (0.1899) | what (0.1583) | that he is not a (-8.2074) | what he is doing . (-6.4053) | 1.802 |
| 10 | test_id | was gone , jane constantly sought the same means… | he (0.2802) | i (0.1818) | he is not a man (-8.5684) | i am not going to (-6.9815) | 1.5869 |
| 11 | test_id | , jane constantly sought the same means of relie… | not (0.1336) | going (0.0999) | not going to be married (-8.2241) | going to be married . (-7.5243) | 0.6998 |
| 12 | test_id | sought the same means of relief . " he has made … | the (0.1686) | it (0.1082) | the matter . " " (-7.1644) | it . " " i (-5.8939) | 1.2705 |
| 13 | test_id | same means of relief . " he has made me so happy… | so (0.0936) | in (0.0832) | so much attached to me (-9.1745) | in love with me . (-7.6173) | 1.5572 |
| 14 | test_id | means of relief . " he has made me so happy , " … | the (0.2021) | love (0.1092) | the country . " " (-6.1154) | love with me . " (-5.9696) | 0.1458 |
| 15 | test_ood | chapter xvii . chapter xviii . chapter xix . cha… | sir (0.1307) | chapter (0.0789) | sir james , chapter xvii (-14.3366) | chapter iv . chapter xiv (-7.7999) | 6.5367 |
| 16 | test_id | has made me so happy , " said she , one evening … | not (0.2065) | no (0.1467) | not been so much surprised (-9.8844) | no idea that he had (-7.1237) | 2.7608 |
| 17 | test_id | made me so happy , " said she , one evening , " … | been (0.179) | thought (0.0797) | been so much surprised , (-9.8431) | thought of it , but (-7.8009) | 2.0422 |
| 18 | test_ood | . chapter xx . chapter xxi . chapter xxii . chap… | great (0.0401) | good (0.0391) | great deal of good - (-10.0687) | good - humoured man , (-9.3065) | 0.7622 |
| 19 | test_ood | chapter xx . chapter xxi . chapter xxii . chapte… | of (0.465) | who (0.1203) | of the most important nature (-11.9754) | who had been in the (-10.2073) | 1.7681 |
| 20 | test_id | one evening , " by telling me that he was totall… | well (0.1388) | much (0.1347) | well as i could , (-5.4744) | much as possible , " (-5.4511) | 0.0232 |
| 21 | test_id | that he was totally ignorant of my being in town… | i (0.3162) | as (0.052) | i am sure i am (-6.724) | as much as i can (-6.334) | 0.3899 |
| 22 | test_id | he was totally ignorant of my being in town last… | i (0.1749) | what (0.0963) | i am sure i am (-7.5467) | what is it ? " (-6.5171) | 1.0296 |
| 23 | test_id | ignorant of my being in town last spring ! i had… | know (0.1816) | do (0.0878) | know that he had been (-8.5647) | do it ? " " (-4.6969) | 3.8677 |
| 24 | test_ood | chapter xxiv . chapter i . sir walter elliot , o… | , (0.1675) | in (0.1323) | , and who had been (-8.7569) | in his own house . (-8.3802) | 0.3767 |
| 25 | test_ood | i . sir walter elliot , of kellynch hall , in so… | and (0.3561) | but (0.1732) | and he was not a (-10.0894) | but he was not a (-9.3671) | 0.7222 |
| 26 | test_id | had not believed it possible . " " i suspected a… | a (0.1115) | so (0.0608) | a very fine thing , (-9.3456) | so . " " he (-7.6714) | 1.6742 |
| 27 | test_ood | of kellynch hall , in somersetshire , was a man … | old (0.0536) | hour (0.0263) | old man , and who (-9.7186) | hour or two , and (-7.5876) | 2.131 |
| 28 | test_id | " " i suspected as much , " replied elizabeth . … | were (0.1743) | are (0.1589) | were not so much surprised (-10.4202) | are not going to be (-7.8625) | 2.5576 |
| 29 | test_ood | kellynch hall , in somersetshire , was a man who… | , (0.1969) | man (0.0612) | , and , good - (-13.6427) | man , and there was (-8.7026) | 4.9401 |
| 30 | test_ood | , was a man who , for his own amusement , never … | the (0.1654) | his (0.1332) | the world . he had (-9.8504) | his own mind . he (-8.4998) | 1.3507 |
| 31 | test_id | , " replied elizabeth . " but how did he account… | own (0.0836) | father (0.0815) | own . " " i (-7.6694) | father . " " i (-7.069) | 0.6003 |
| 32 | test_id | " replied elizabeth . " but how did he account f… | , (0.3231) | . (0.3177) | , and they were not (-7.3925) | . " " no , (-5.6968) | 1.6957 |
| 33 | test_ood | , for his own amusement , never took up any book… | was (0.4033) | he (0.3675) | was no one in the (-7.599) | he was , and the (-7.4916) | 0.1075 |
| 34 | test_id | " but how did he account for it ? " " it must ha… | was (0.1465) | i (0.0646) | was not his own . (-9.4031) | i had never seen . (-9.0773) | 0.3258 |
| 35 | test_id | but how did he account for it ? " " it must have… | had (0.2448) | could (0.101) | had not been so much (-9.6513) | could not have wished to (-8.3044) | 1.3469 |
| 36 | test_id | account for it ? " " it must have been his siste… | but (0.1852) | and (0.1547) | but i am sure it (-8.0913) | and which i have not (-8.0045) | 0.0868 |
| 37 | test_ood | book but the baronetage ; there he found occupat… | the (0.1914) | which (0.1738) | the respect of his own (-10.8688) | which he had not been (-8.9128) | 1.956 |
| 38 | test_id | " it must have been his sisters ' doing . they w… | to (0.121) | a (0.0668) | to be a good deal (-11.8805) | a good deal of money (-7.9391) | 3.9414 |
| 39 | test_id | must have been his sisters ' doing . they were c… | to (0.2196) | . (0.1252) | to be in the country (-10.8877) | . " " i am (-7.5777) | 3.31 |
| 40 | test_id | been his sisters ' doing . they were certainly n… | than (0.2143) | . (0.159) | than he had ever been (-8.4723) | . " " oh , (-7.4055) | 1.0668 |
| 41 | test_ood | he found occupation for an idle hour , and conso… | future (0.0131) | past (0.0074) | future , and the remnant (-13.9308) | past , and by the (-10.6972) | 3.2337 |
| 42 | test_id | his sisters ' doing . they were certainly no fri… | his (0.1864) | the (0.1632) | his own way than in (-9.8187) | the world than that of (-8.0206) | 1.7981 |
| 43 | test_ood | for an idle hour , and consolation in a distress… | and (0.2893) | but (0.1778) | and the first of the (-12.7266) | but , as he had (-10.5867) | 2.14 |
| 44 | test_id | doing . they were certainly no friends to his ac… | i (0.1991) | " (0.17) | i am sure i am (-8.5699) | " " i am sure (-6.6266) | 1.9433 |
| 45 | test_id | they were certainly no friends to his acquaintan… | i (0.3156) | he (0.2263) | i have been so much (-11.0173) | he was in the habit (-9.5682) | 1.4491 |
| 46 | test_ood | hour , and consolation in a distressed one ; the… | , (0.0318) | faculties (0.0255) | , not a man of (-15.6209) | faculties of his faculties , (-12.0192) | 3.6017 |
| 47 | test_id | were certainly no friends to his acquaintance wi… | are (0.136) | were (0.1218) | are in the habit of (-8.1488) | were at home , i (-7.6947) | 0.4541 |
| 48 | test_id | which i cannot wonder at , since he might have c… | own (0.0335) | father (0.0132) | own will will be a (-13.193) | father is not to be (-10.8529) | 2.3401 |
| 49 | test_ood | into admiration and respect , by contemplating t… | had (0.0935) | looked (0.0468) | had been accustomed to do (-10.277) | looked at her , and (-7.1975) | 3.0796 |
| 50 | test_ood | admiration and respect , by contemplating the li… | to (0.1344) | away (0.1166) | to the door , and (-7.6971) | away from her , and (-6.9962) | 0.7009 |
| 51 | test_ood | and respect , by contemplating the limited remna… | the (0.3253) | to (0.0723) | the little room , and (-11.8678) | to her , as if (-8.4845) | 3.3833 |
| 52 | test_id | might have chosen so much more advantageously in… | not (0.2843) | be (0.1437) | not be happy . " (-7.6561) | be happy . " " (-7.5741) | 0.082 |
| 53 | test_id | in many respects . but when they see , as i trus… | will (0.2455) | are (0.1322) | will not be happy . (-8.8197) | are not happy . " (-7.4461) | 1.3736 |
| 54 | test_ood | remnant of the earliest patents ; there any unwe… | day (0.0645) | moment (0.0389) | day , and the last (-11.3612) | moment , and then , (-10.1603) | 1.2009 |
| 55 | test_id | many respects . but when they see , as i trust t… | be (0.2614) | not (0.174) | be very glad to see (-8.0483) | not be able to be (-8.0081) | 0.0402 |
| 56 | test_ood | the earliest patents ; there any unwelcome sensa… | and (0.2818) | but (0.1271) | and the last century , (-12.6498) | but he had not been (-9.8141) | 2.8357 |
| 57 | test_id | see , as i trust they will , that their brother … | i (0.1378) | they (0.1155) | i am not happy , (-9.3785) | they will not be happy (-8.7209) | 0.6576 |
| 58 | test_ood | sensations , arising from domestic affairs chang… | was (0.2446) | of (0.1575) | was in the dark , (-8.8492) | of the house had been (-6.9341) | 1.9151 |
| 59 | test_id | they will , that their brother is happy with me … | happy (0.1275) | able (0.0687) | happy in the world , (-9.1562) | able to do so , (-8.471) | 0.6852 |
| 60 | test_id | that their brother is happy with me , they will … | can (0.0951) | have (0.0882) | can do , we can (-9.0027) | have done . " " (-7.1448) | 1.858 |
| 61 | test_ood | pity and contempt as he turned over the almost e… | , (0.1749) | . (0.1391) | , and the other , (-12.1278) | . he had not been (-9.5813) | 2.5465 |
| 62 | test_id | brother is happy with me , they will learn to be… | be (0.2872) | do (0.048) | be in the country . (-9.3162) | do . " " i (-8.0313) | 1.2849 |
| 63 | test_id | to be contented , and we shall be on good terms … | important (0.0399) | desirable (0.0374) | important thing , " said (-7.6769) | desirable thing , " said (-7.033) | 0.6439 |
| 64 | test_id | be contented , and we shall be on good terms aga… | thing (0.1684) | , (0.0677) | thing , " said the (-6.6705) | , " said mr . (-6.2623) | 0.4081 |
| 65 | test_id | we shall be on good terms again : though we can … | the (0.1452) | mrs (0.1153) | the young man , " (-7.2149) | mrs . jennings . " (-4.8308) | 2.3841 |
| 66 | test_id | good terms again : though we can never be what w… | i (0.1413) | it (0.0865) | i have not been in (-10.0641) | it is not to be (-7.3758) | 2.6883 |
| 67 | test_id | terms again : though we can never be what we onc… | have (0.2064) | am (0.1735) | have not been in the (-9.168) | am sure i have not (-8.4656) | 0.7024 |
| 68 | test_id | : though we can never be what we once were to ea… | of (0.1892) | it (0.0922) | of the most agreeable person (-13.4023) | it . " " i (-6.9218) | 6.4805 |
| 69 | test_id | though we can never be what we once were to each… | say (0.2559) | speak (0.1025) | say that you have been (-8.019) | speak of it . " (-6.7037) | 1.3153 |
| 70 | test_ood | his own history with an interest which never fai… | with (0.0963) | who (0.0901) | with a look of surprise (-10.4956) | who was not in the (-9.8997) | 0.5959 |
| 71 | test_ood | history with an interest which never failed . th… | , (0.3198) | in (0.1054) | , was not a man (-11.3153) | in the passage , was (-8.5468) | 2.7685 |
| 72 | test_id | most unforgiving speech , " said elizabeth , " t… | of (0.2386) | . (0.1405) | of her . " " (-7.2906) | . " " oh ! (-6.4484) | 0.8421 |
| 73 | test_id | , " said elizabeth , " that i ever heard you utt… | being (0.0414) | heart (0.0381) | being in the room . (-10.2927) | heart . " " i (-6.9583) | 3.3344 |
| 74 | test_ood | the favourite volume always opened : " elliot of… | of (0.2832) | . (0.1668) | of the lady , and (-10.5316) | . " " oh , (-7.1637) | 3.3679 |
| 75 | test_ood | favourite volume always opened : " elliot of kel… | the (0.0802) | mr (0.0501) | the lady , and the (-11.4809) | mr . collins . " (-7.6912) | 3.7898 |
| 76 | test_ood | volume always opened : " elliot of kellynch hall… | , (0.2815) | . (0.1859) | , and mrs . bennet (-8.759) | . " " oh , (-7.2154) | 1.5436 |
| 77 | test_id | that i ever heard you utter . good girl ! it wou… | you (0.3811) | it (0.2032) | you not have been so (-9.2105) | it not be so ? (-6.6592) | 2.5513 |
| 78 | test_id | ever heard you utter . good girl ! it would vex … | me (0.1782) | it (0.1778) | me ? " " yes (-4.8608) | it ? " " yes (-4.5787) | 0.282 |
| 79 | test_id | good girl ! it would vex me , indeed , to see yo… | you (0.2462) | i (0.2085) | you should not have been (-8.0949) | i am not going to (-7.4423) | 0.6526 |
| 80 | test_id | it would vex me , indeed , to see you again the … | to (0.2956) | away (0.2037) | to the house ? " (-5.6066) | away ? " " i (-4.4041) | 1.2025 |
| 81 | test_ood | elliot , born march 1 , 1760 , married , july 15… | the (0.0424) | st (0.0316) | the house , and the (-11.4706) | st . john , the (-9.1115) | 2.3591 |
| 82 | test_ood | march 1 , 1760 , married , july 15 , 1784 , eliz… | the (0.174) | which (0.0769) | the county , and the (-11.9648) | which mrs . bennet had (-10.0029) | 1.962 |
| 83 | test_id | , indeed , to see you again the dupe of miss bin… | , (0.6006) | ? (0.2774) | , he had been so (-9.1486) | ? " " no , (-4.4224) | 4.7262 |
| 84 | test_id | indeed , to see you again the dupe of miss bingl… | had (0.244) | was (0.1918) | had been at the house (-9.8036) | was gone ? " " (-5.2306) | 4.573 |
| 85 | test_ood | , married , july 15 , 1784 , elizabeth , daughte… | was (0.2384) | had (0.2105) | was a little too much (-12.9997) | had been a great deal (-10.0218) | 2.9779 |
| 86 | test_id | to see you again the dupe of miss bingley's pret… | me (0.2151) | you (0.202) | me ? " " i (-4.6762) | you ? " " i (-4.6692) | 0.007 |
| 87 | test_id | you again the dupe of miss bingley's pretended r… | and (0.3304) | " (0.0596) | and that he had been (-8.8285) | " said miss darcy , (-6.8714) | 1.9571 |
| 88 | test_id | again the dupe of miss bingley's pretended regar… | that (0.0827) | when (0.0565) | that he had been so (-10.3989) | when he came to town (-9.0494) | 1.3495 |
| 89 | test_ood | , 1784 , elizabeth , daughter of james stevenson… | been (0.1024) | taken (0.0566) | been a little too much (-13.6909) | taken a good deal of (-9.3862) | 4.3047 |
| 90 | test_ood | 1784 , elizabeth , daughter of james stevenson ,… | on (0.11) | to (0.074) | on the same day , (-13.2598) | to the house , and (-9.8596) | 3.4002 |
| 91 | test_ood | elizabeth , daughter of james stevenson , esq . … | and (0.1473) | who (0.1035) | and has been a great (-11.9918) | who had been in the (-10.0966) | 1.8952 |
| 92 | test_ood | , daughter of james stevenson , esq . of south p… | , (0.2496) | in (0.1332) | , and the most important (-13.1656) | in the country , and (-8.5302) | 4.6355 |
| 93 | test_id | pretended regard . " " would you believe it , li… | being (0.1255) | own (0.0376) | being so much more than (-11.6632) | own ? " " i (-7.1133) | 4.5499 |
| 94 | test_id | " " would you believe it , lizzy , that when he … | be (0.2987) | have (0.1376) | be a great deal more (-8.9176) | have been a great deal (-8.8396) | 0.078 |
| 95 | test_id | would you believe it , lizzy , that when he went… | him (0.327) | me (0.2538) | him from being so much (-9.035) | me from saying that he (-6.9139) | 2.1211 |
| 96 | test_id | you believe it , lizzy , that when he went to to… | being (0.2624) | having (0.077) | being so much more than (-10.9432) | having been able to be (-9.6653) | 1.278 |
| 97 | test_id | believe it , lizzy , that when he went to town l… | to (0.1554) | away (0.0906) | to be married , and (-9.1467) | away from me . i (-7.6375) | 1.5093 |
| 98 | test_id | it , lizzy , that when he went to town last nove… | to (0.1549) | . (0.1488) | to the house . i (-8.4603) | . " " oh , (-6.9059) | 1.5544 |
| 99 | test_ood | lady ( who died 1800 ) he has issue elizabeth , … | , (0.2991) | - (0.0783) | , and a little more (-13.3932) | - - a - - (-7.6159) | 5.7774 |
| 100 | test_id | he went to town last november he really loved me… | a (0.1881) | no (0.136) | a good deal of it (-7.7167) | no reply , " said (-5.3443) | 2.3724 |
| 101 | test_ood | ; anne , born august 9 , 1787 ; a still - born s… | the (0.1177) | been (0.1129) | the effect of the first (-13.0363) | been the case , and (-9.4294) | 3.6069 |
| 102 | test_ood | , born august 9 , 1787 ; a still - born son , no… | of (0.282) | to (0.1816) | of the august , and (-12.9264) | to have been in the (-11.0068) | 1.9196 |
| 103 | test_ood | , 1787 ; a still - born son , november 5 , 1789 … | house (0.0141) | point (0.0107) | house of the old man (-12.7544) | point of which she had (-9.7167) | 3.0377 |
| 104 | test_ood | still - born son , november 5 , 1789 ; mary , bo… | the (0.1271) | it (0.0771) | the hands of the two (-10.2765) | it was not to be (-8.561) | 1.7156 |
| 105 | test_id | coming down again ? " " he made a little mistake… | of (0.1806) | , (0.1242) | of the most important , (-14.0395) | , and he had not (-10.1664) | 3.873 |
| 106 | test_id | down again ? " " he made a little mistake , to b… | the (0.3096) | mr (0.0963) | the young man , who (-9.2542) | mr . darcy , and (-8.342) | 0.9121 |
| 107 | test_id | again ? " " he made a little mistake , to be sur… | , (0.3098) | . (0.1377) | , and the other , (-10.5453) | . " i am sure (-8.0986) | 2.4467 |
| 108 | test_ood | november 5 , 1789 ; mary , born november 20 , 17… | . (0.2211) | , (0.1908) | . " i have been (-9.3538) | , and he had not (-8.5528) | 0.801 |
| 109 | test_id | " " he made a little mistake , to be sure ; but … | return (0.0856) | own (0.0834) | return to the house , (-7.9905) | own account , and the (-7.3955) | 0.595 |
| 110 | test_id | made a little mistake , to be sure ; but it is t… | the (0.085) | he (0.0727) | the other , who had (-12.5727) | he had not been able (-11.4598) | 1.1129 |
| 111 | test_ood | , born november 20 , 1791 . " precisely such had… | of (0.4058) | that (0.1301) | of the two , that (-10.4626) | that he had not been (-8.2433) | 2.2193 |
| 112 | test_ood | born november 20 , 1791 . " precisely such had t… | the (0.3365) | his (0.1927) | the two , that the (-10.7623) | his own , that the (-10.2625) | 0.4998 |
| 113 | test_id | sure ; but it is to the credit of his modesty . … | own (0.0659) | mind (0.0522) | own mind was not to (-11.8501) | mind was not to be (-10.1036) | 1.7465 |
| 114 | test_id | but it is to the credit of his modesty . " this … | - (0.2035) | opinion (0.0997) | - humour , and the (-9.379) | opinion of him was not (-8.706) | 0.673 |
| 115 | test_ood | such had the paragraph originally stood from the… | in (0.082) | as (0.08) | in which he had been (-8.3008) | as if he had been (-7.4317) | 0.8691 |
| 116 | test_ood | originally stood from the printer's hands ; but … | the (0.284) | his (0.264) | the letter , had been (-8.9175) | his departure , had been (-8.5365) | 0.381 |
| 117 | test_id | modesty . " this naturally introduced a panegyri… | she (0.1499) | he (0.1283) | she had been a little (-9.953) | he had not been so (-8.8419) | 1.1112 |
| 118 | test_id | " this naturally introduced a panegyric from jan… | been (0.1924) | not (0.1508) | been a very good - (-12.1371) | not been at home , (-9.0218) | 3.1152 |
| 119 | test_ood | walter had improved it by adding , for the infor… | and (0.1388) | " (0.0686) | and the date of the (-10.3678) | " said he , " (-7.0023) | 3.3656 |
| 120 | test_id | naturally introduced a panegyric from jane on hi… | her (0.198) | himself (0.166) | her , and that he (-7.7688) | himself , and that he (-7.7542) | 0.0147 |
| 121 | test_ood | adding , for the information of himself and his … | of (0.4119) | and (0.2174) | of the family , and (-8.476) | and daughter . " " (-6.7002) | 1.7757 |
| 122 | test_ood | for the information of himself and his family , … | , (0.6193) | . (0.1372) | , and i have no (-9.7051) | . " " oh , (-6.3733) | 3.3318 |

## 8. 诚实边界

- beam 提高的是候选路径的对数似然排序，不保证更贴合真实续写；teacher-forced 对照若未显示优势，应以对照表数字为准。
- 对数似然受长度与归一化方式影响，跨归一化比较时必须注明打分口径。
- 本工具未训练、未改动模型权重；仅在已有 checkpoint 上做推理评估。
