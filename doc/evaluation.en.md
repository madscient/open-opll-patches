# Estimating OPLL Built-in Patch Parameters and Evaluating Them by Waveform Comparison

> English version. The Japanese version ([evaluation.md](evaluation.md)) is the original.

## Abstract

The built-in patches of OPLL-family FM sound chips are listed in datasheets by instrument name only, and their patch parameters are not published. In this study, we propose a method for estimating built-in patch parameters solely from the waveforms and spectra of recordings of real chips, and evaluating the estimates by direct waveform comparison on the same real chip. The proposed method consists of (1) a preliminary identifiability study using randomly generated user patches, (2) coarse estimation by envelope and line-spectrum matching, among other means, and (3) verification in which the estimated values are played as a user patch on the same real chip and the waveforms are compared directly with those of the built-in patch. Parameter combinations that are acoustically indistinguishable are made explicit as equivalence classes, and a representative value is chosen by a mechanical rule. We estimated 15 patches each for the YM2413B, YMF281B-D, and YM2423B-X, plus 5 rhythm sounds, and also verified the final YM2413B values on a YM2413-M, and verified them with several evaluation metrics. For the VRC7, we present reference results obtained from emulator rendering.

## 1. Introduction

OPLL-family FM sound chips (YM2413, YMF281, YM2423, VRC7, etc.) contain 15 melodic patches and rhythm patches based on 2-operator FM synthesis. In addition to selecting and playing a built-in patch, the user can define an arbitrary user patch by writing 8 bytes to registers 00h–07h. The parameters of the built-in patches themselves, however, are not published: Yamaha's catalog [1] lists only the instrument names, and does not give the built-in patch parameter values.

If a built-in patch could be reproduced as a user patch, it would become possible to fine-tune the patch, port it to other chips, and verify emulation.

The problem of obtaining FM synthesis parameters from sound has been studied for a long time, ever since FM synthesis itself was proposed [2]. FM matching with genetic algorithms [3] and recent deep-learning-based synthesizer parameter estimation [5] search for parameters that produce a sound close to a target sound. On the other hand, it has recently been pointed out again that in 2-operator FM, different parameter configurations can give similar spectra, making estimation non-unique [4]. These studies mainly address the estimation of continuous parameters; they do not verify all fields of a real chip's discrete registers by direct comparison with the same chip.

For OPLL built-in patches, existing patch tables and emulators exist. According to its author's explanation, one representative table was made by ear, is explicitly stated not to be exact, and is published labeled CC BY-SA (with no version indicated) [6]. The sources of patch data in emulators come from multiple lineages [8,9], and records of ROM dumps obtained by die shots and debug modes have also been published [10]. This study is characterized by not referring to those values, and estimating solely from recordings of real chips.

The purpose of this study is to establish a method for estimating built-in patch parameters solely from recordings of real chips, without using existing patch tables. This document focuses in particular on the evaluation method of playing the estimated values on the same real chip and comparing the waveforms directly with those of the built-in patch. What is obtained here is not the values inside the ROM themselves, but acoustically indistinguishable user-patch representations, that is, equivalence classes and their representative values. With this distinction made clear, we propose the estimation and verification procedure.

This document is organized as follows. Section 2 sets out the identifiability problem, and Section 3 describes the estimation method. Section 4 presents the evaluation method, Section 5 the results, and Section 6 a trial of an alternative estimation method, followed by discussion in Section 7 and limitations and future work in Section 8.

![Experimental setup and the flow of estimation and verification](images/fig1-experimental-setup.en.png)

## 2. Problem Setting for Parameter Identification

Each patch consists of two operators, a modulator and a carrier, and is represented by a total of 24 fields, including AM/PM, EGT, KSR, MULT, KSL, TL, FB, half-wave rectification, AR, DR, SL, and RR. These are packed into the 8 bytes of the user patch registers 00h–07h.

When identifying parameters from an acoustic signal, not every field is determined uniquely. For example, MULT values 10 and 11 give the same multiplier. When SL=0, DR does not appear in the sound. For the modulator, (EGT=1, RR=arbitrary) and (EGT=0, RR=0) give the same decay. There are also combinations, such as neighboring fast AR values, where the difference falls below the recording noise.

In this study, therefore, indistinguishable combinations are made explicit as equivalence classes, and the representative value is chosen by the mechanical rule: "the smallest 8-byte sequence among the equivalence class when compared in order from 00h." This keeps human arbitrariness out of the choice of values.

Before estimation, we used randomly generated user patches as provisional ground truth, and counted in a model the waveform differences when a parameter is shifted by one step and the occurrence of equivalent combinations, in order to examine identifiability in advance. This study is also a design for verifying the tools without using the values of existing tables as ground truth.

## 3. Estimation Method

### 3.1 Recording Setup

Register write sequences were prepared in VGM format, sent to real chips, and the line output was recorded. Three measurement rigs were used depending on the period and purpose (SPFM Light [11] + RE1-YM2413 module [15], MGA [12] + MSE cartridge [13], and RE1 motherboard (RE1-MB00 Ver. 1.3) [14]), and the final verification over all blocks (a single F-number) was unified on the RE1 motherboard, and check of the final YM2413B values was also performed on a YM2413-M mounted on the MSE (Section 5). The clock is 3.579545 MHz (nominal; the clock itself was not measured, and the pitch ratio of the real chips was 1.00000–1.00002 relative to the calculated value). Two audio interfaces were used for recording: a Roland DUO-CAPTURE for the RE1 rig, and the line input of a CUBILUX HLMS-C4 for the SPFM Light rig and the MGA + MSE rig. All recordings were saved as 48 kHz, 16-bit stereo files, and only the left channel was analyzed. The RE1 recordings, however, passed through a 44.1 kHz stage before being saved, so their usable bandwidth is limited to about 22 kHz. Input settings such as the input terminal type and knob positions were not recorded. The stage that reads fields from recordings was never run on the RE1; it was performed on the SPFM Light and the MGA+MSE. The RE1 was used for part of the waveform comparison, the rhythm sounds, and the final evaluation. The real chips used were one unit each of the YM2413B, YM2413-M, YMF281B-D, YMF281-D, and YM2423B-X, identified by their markings (the marking codes are not published). Because judgment from the built-in patch values cannot distinguish the YM2413 from the YM2413B, the model names were confirmed from the markings. The YMF281B-D was used for the final YMF281 evaluation and the rhythm recordings; some YMF281 recordings do not distinguish which unit was measured. The oscillator source of each rig was not recorded (the MSE is recorded as using a crystal).

For the VRC7, because there is no environment for playing a real chip, the values were estimated from rendering by a model (Nuked-OPLL [7]). The analysis side reads send-time logs and other records in addition to WAV files.

### 3.2 Current Estimation Method (Coarse Estimation)

The final values were obtained with a dedicated measurement for each field. A song in which each field appears in the sound was prepared, and the value was read from recordings of the built-in patch. The main methods were reading the envelope by switching to a known patch during sounding, matching the line spectrum of a sustained tone against a model rendering, and stopping the LFO or envelope with the TEST register. For fields that could not be read this way, candidate user patches and the built-in patch were played on the same chip and the value with the closest waveform was chosen.

For each parameter group, coarse estimation was performed using a measurement to which it is highly sensitive (Table 1).

- Carrier envelope (AR/DR/SL/RR/KSR/KSL): reading the envelope, discontinuities when switching patches, and measurement with probe patches.
- MULT, FB, half-wave rectification, modulator effective TL: matching the line spectrum of a sustained tone against the line spectrum of a user patch rendered in a model.
- Modulator envelope: tracking the change in effective TL over time, and switch-reading without going through key-on.
- AM/VIB: comparing recordings with the LFO stopped via bit 1 of TEST register 0Fh against recordings with it running. The method used may differ by chip and patch; the per-field methods are distinguished in the procedure table.
- Some switch-discontinuity measurements go through a model.

Table 1: Tools that decided the final values (4 chips × 15 patches × 24 fields = 1440 fields)

| Deciding tool | Fields |
|---|---:|
| Tools reading from recordings | 829 |
| Measurements for patches that cannot be read directly | 358 |
| Waveform comparison | 225 |
| Tools not in the procedure (28 YM2413B fields: part of the carrier envelope and AM/VIB of No. 13) | 28 |

On the three real chips (1080 fields), 936 fields had been decided before waveform comparison. Of these, 927 were the same as the final value, 4 were different values that sound the same, and 5 were different values. The remainder comprised 37 fields with multiple candidates and 107 fields with no value; the fields with no value were concentrated in modulator AR (44 fields), KSR (24), and DR (20). The first VRC7 version mixes in 22 fields decided by waveform comparison, so the VRC7 is excluded from the initial-estimate counts.

### 3.3 Direct Comparison on the Same Chip

After coarse estimation, the values were refined by playing the estimated values as a user patch on the same real chip, alternating with the built-in patch in the same song, and comparing the waveforms directly. By placing the judgment of candidates in comparison on the same chip, the final judgment becomes less dependent on emulator accuracy and on the characteristics of the analog path.

In the comparison, factors other than patch differences were suppressed by measures such as playing a sound to erase the remainder of the previous note first, making the key-on interval an integer multiple of the envelope tick, aligning the write sequences, and evaluating the power of the difference segment by segment. The variation when the same built-in patch is compared with itself was taken as the "distinguishability limit," and a match was judged when the waveform difference of the final value was within that limit + 1.5 dB.

Furthermore, as a sensitivity check, the final value was lined up against 26–32 variants with a single field shifted by one step. No patch allowed all shifted variants to be distinguished; on the three real chips, 344 of 1295 shifted variants (about one quarter) could not be distinguished. Candidates for an equivalence class were not adopted on model-based criteria alone; only those that showed no difference when re-recorded on real hardware were adopted. For strong-feedback patches (YM2413B No. 15; YMF281 Nos. 2, 3, and 10; YM2423 Nos. 4 and 14), however, the equivalence-class search was cut off and the previous 8-byte values remain.

### 3.4 Rhythm Patches

The rhythm patches (BD, HH, SD, TOM, CYM) differ in structure by sound (BD is 2-operator FM and TOM is a sine wave), and those containing noise components vary from note to note, so they were measured using the average power curve over many hits, phase alignment of the attack, magnitudes per frequency band, and similar means. The rhythm sounds are outside the scope of check and the paired comparison. After the values were fixed, the rhythm sounds alone were also compared against model output; this was not used to decide any value.

## 4. Evaluation Method

Evaluation was performed from the following four points.

1. Verification of the tools: each estimation tool was applied to random user patches with known answers. The 28 YM2413B fields, however, were decided by old tools outside the public list or by disposable readings, and are disclosed as an exception to this verification.
2. Direct comparison of the final values (check, Figure 2B): the user patch with the estimated values, the built-in patch, and patches with a single field shifted by one step (26–32 variants, excluding AM and VIB) were mixed into the same song on the same chip, and the power of the difference divided by the power of the built-in patch was computed in dB for each segment (8 segments under the unified 1.0 s conditions). The built-in patch was played 8 times, and each note was compared with the nearest built-in patch note. The difference obtained by comparing the same built-in patch with itself by the same method was taken as the "distinguishability limit," and the evaluation score was the difference from that limit averaged over segments, notes, and blocks. A score within 1.5 dB on a real chip (within 6.0 dB in the model) was treated as indistinguishable. This threshold was determined empirically and is not a statistically derived value. In tests hiding fields of a user patch with a known answer, AR was decided incorrectly in 2 of 4 cases. Notes whose writes were delayed by more than 1.5 ms were excluded based solely on the send-time log, and how well the sound matched was not used in the exclusion decision. (Re-measured under unified conditions; see Section 5.)
3. Re-evaluation by magnitude ratio over time: magnitude ratios were compared over time, from 2 ms after key-on through after release. Three of the five corrected patches described below were found this way.
4. Re-evaluation over broader conditions (pairdiff, Figure 2A): the built-in patch and the user patch with the estimated values were played consecutively in pairs at the same position within the envelope tick (with the position within the tick varied for each pair), aligned by cross-correlation, subtracted pair by pair, and the averaged residual waveform was evaluated segment by segment. The key-on step appearing on the built-in-patch side due to the measurement rig (RE1; magnitude 0.0019, time constant 8.5 ms; confirmed absent on a different rig with a different chip individual) was subtracted, and pairs more than 8× away from the pair median were removed as alignment failures. Short notes (press length 0.18 s, blocks 0–7, 10 pairs) were evaluated in segments of 0–2, 2–6, 6–20, 20–60, and 60–180 ms and after release; long notes (1.6 s, blocks 1, 3, 5, 7, 4 pairs) were evaluated in segments bounded at 0, 0.1, 0.4, 0.8, 1.2, and 1.6 s and after release. The metric was the average power of the difference in dB relative to the largest segment power for that note, and the noise was taken as the error of the mean obtained from the scatter among pairs. If there was even one segment where the difference exceeded the noise (taken as −35 dB when smaller) by more than 10 dB for short notes or 7.5 dB for long notes, it was judged that "a difference remains." These thresholds were determined by measuring the false-detection rate with built-in-vs-built-in pairs (45 patches) and choosing, from sign-flipped chance samples, the smallest pair of thresholds for which the proportion of patches judged by chance to have a remaining difference was at most 5% on every chip. The measured false-detection rate was 3.6% overall (2.9–4.7% by chip); under the old criterion (6 dB above the noise) it had been 20.2% overall. The thresholds were determined for the stated numbers of pairs and blocks and must be re-determined if those conditions change. The thresholds were chosen and the 3.6% false-detection rate was measured on the same samples, so it is not a false-detection rate on an independent sample.

![Logic of waveform comparison](images/fig2-waveform-comparison.en.png)

Figure 2: Logic of the waveform comparison. A is the paired comparison (pairdiff) and B is check. The waveforms in A are a schematic of the procedure, not measured waveforms. The offset between the built-in patch and the estimated values is exaggerated for legibility, and the residual is shown scaled by 1.5. In the paired comparison using the values before the five patches were corrected, 14/15 patches on each chip had no remaining difference (Section 5).

## 5. Results

For the final values, in check under unified conditions (blocks 2 and 4, press length 1.0 s, all on the RE1, same day), the patches matching within the 1.5 dB threshold numbered 15/15 for the YM2413B (score range −1.1 to +1.0 dB), 12/15 for the YMF281B-D (score range of matching patches −1.1 to +0.2 dB; the ones that did not match were No. 13 at +2.0 dB, No. 14 at +1.6 dB, and No. 15 at +15.7 dB), and 15/15 for the YM2423B-X (−1.4 to +0.9 dB). The YMF281B-D No. 15 has strong feedback and cannot be compared. For the VRC7, within the scope of model rendering, 15/15 patches matched (−3.0 to −0.2 dB) (reference results). The 5 rhythm sounds could be explained by values common to the three real chips (the YMF281B-D for the YMF281). These results are shown in Table 2 together with the numbers of patches for which an equivalence class remains.

The paired comparison was re-recorded under a single set of conditions using the values before the five patches were corrected, and when counted with the thresholds re-determined from the false-detection rate, the patches with no remaining difference numbered 14/15 for the YM2413B, 14/15 for the YMF281B-D, and 14/15 for the YM2423B-X. The three that remained, YM2413B No. 11, YMF281B-D No. 14, and YM2423B-X No. 9, each exceeded the threshold by only a small margin. YM2413B No. 11 and YM2423B-X No. 9 did not reproduce in another recording of the same values, but the long note of YMF281B-D No. 14 was not re-recorded with the same values. The paired-comparison thresholds did not detect the pre-correction misses in the five patches described below. The expected number of patches exceeding the threshold by chance is about 1.6 (45 patches × 3.6%), so this is within what chance explains. Note that "no remaining difference" means there is no difference larger than about −25 dB for short notes and about −27.5 dB for long notes; it does not rule out smaller differences.


Afterwards, a finer re-examination using the paired-comparison recordings led to one-field corrections in five patches (YM2413B Nos. 1, 6, and 14; YM2423 No. 1; YMF281 No. 6). All five corrected patches were re-recorded the next day under the same unified conditions on the RE1 and passed check (score range −0.5 to +0.2 dB). The pre-correction values had also passed check, however, so check cannot detect these misses. The correction to YMF281 No. 6 is less certain than the other four. In addition, check of the final values on a YM2413-M mounted on the MSE passed for 15/15 patches (score range −2.4 to +1.2 dB). Because the limit is re-measured for each rig, the dB values themselves cannot be compared directly with the RE1, but no patch failed on either the YM2413B on the RE1 or the YM2413-M on the MSE, so at the fineness of this verification no difference is visible between the built-in patches of the YM2413B and the YM2413-M.

Table 2: Results by chip (the paired comparison uses the values before the five patches were corrected in every case; the final YM2413B values also passed 15/15 on the YM2413-M on the MSE)

| Chip | check passes | check score range (matching patches) | No remaining difference in paired comparison | Patches with indistinguishable values remaining (fields) |
|---|---:|---:|---:|---:|
| YM2413B | 15/15 | −1.1 to +1.0 dB | 14/15 | 11 (35) |
| YMF281B-D | 12/15 | −1.1 to +0.2 dB | 14/15 | 10 (18) |
| YM2423B-X | 15/15 | −1.4 to +0.9 dB | 14/15 | 5 (11) |
| VRC7 (model) | 15/15 | −3.0 to −0.2 dB | none | 8 (22) |


## 6. Trial of an Estimation Method Centered on General-Purpose Comparison

Separately from the method used to obtain the final values, we prototyped a method centered on general-purpose comparison to examine whether the dedicated per-field measurements could be reduced. The final values were not changed by this trial. The target was 12 fields in total — AR, DR, SL, RR, EGT, and KSR of both operators — and known values were given for MULT, FB, TL, KSL, half-wave rectification, and AM/VIB.

In carrier coarse estimation, the power envelope is taken from a short note and a 5 s note and compared with computed values for all 245,760 combinations of the six fields. In modulator coarse estimation, the change in modulation depth over time is read from the line spectrum and compared with combinations of the six fields. Waveform comparison starts from the coarse estimates, sweeps fields in groups of two or three, replaces them with the values closest to the built-in patch, and repeats for up to four rounds until the values stop moving. In the additional comparison, indistinguishable candidates are compared on the attack and on a 3 s long note, judged only in the segments where each field is effective. Omitting coarse estimation and performing waveform comparison alone from a distant starting point did not reach the correct answer.

In the model, of 60 fields in five random patches with known answers, 43 fields matched the correct answer, 13 were values indistinguishable from the correct answer, and 4 were errors. On real chips, of 108 fields in three patches each on the YM2413B, YMF281B-D, and YM2423B-X (YM2413B Nos. 3, 7, and 15; YMF281 Nos. 4, 6, and 8; YM2423 Nos. 3, 5, and 10), 73 fields matched the final values (by chip, out of 36 fields each: YM2413B 30, YMF281 24, YM2423 19). Of the 35 differing fields, 17 were combinations that produce the same sound in the chip's operation, and the remaining 18 were values that can sound different. In the additional comparison, the final value matched better in 11 fields, 5 fields could not be distinguished, and 2 fields could not be compared. In no field did the new method's value match better in the segments where that field is effective.

Coarse-estimation misses were also counted. Carrier coarse estimation excluded the final value from the candidates in 57 of 270 fields (21%) across 45 real-chip patches, because in patches with strong feedback or modulation the power envelope does not coincide with the carrier envelope. Even for sounds rendered in the model from the final values, it missed 41 of 270 fields. Modulator coarse estimation missed 10 of 270 fields on real chips, but 193 fields retained multiple candidates and were hardly narrowed down (in the model, 12 misses and 190 with multiple candidates).

The caveats are as follows. On real chips the true values are unknown, so agreement with the final values was counted. In 24 of the 108 fields, the final value itself was also decided by waveform comparison, so the comparison is not independent. The patches tried were selected from those for which coarse estimation did not miss the final values by much. The additional comparison also compared only two to seven candidates, with the final values known. This trial therefore did not cover all parameters, nor does it show that the method can be used for every patch.

Runtime for waveform comparison on real chips was 1.1–6.4 hours per patch, 3.3 hours on average, about 90% of which was recording. In the model it was 23–54 minutes per patch; coarse estimation on the computer took 6–8 minutes per patch for the carrier and 3.5–4 minutes for the modulator. The additional comparison took 84 minutes in total (28 + 56 minutes, excluding re-checks) for 18 fields in seven of the nine patches. No human hands were on the rig during waveform comparison. Patch selection, transcribing starting points and search ranges from the coarse-estimation results, and choosing candidates for the additional comparison were manual work, however. In the current method as well, exchanging chips and rigs, entering results into tables, and choosing values for fields where measurements disagreed involved human work.

The records do not tell the total time taken by the current method as a whole, or which fields' values were chosen by a person. Nor do they tell the result of running the new method end to end with fields other than the 12 also hidden, whether the same result would be obtained for the 36 patches not tried, the cause of some fields where coarse estimation missed only on real chips, or the correct values of the seven fields left by the additional comparison (5 indistinguishable and 2 that could not be compared).

## 7. Discussion

The key point of the proposed method is using the same real chip as the measuring instrument. Because candidates are played as user patches on the same chip, the effects of the analog path and recording conditions cancel out, and the judgment concentrates on differences in the patch parameters inside the chip. Measurements that exploit discontinuities when switching patches can also judge a match without going through a model, on the premise that the envelope and phase are continuous.

Making equivalence classes explicit is important for distinguishing acoustic reproduction from recovery of the ROM values. For fields that do not appear in the sound, unique determination is impossible in principle. Combinations whose difference is at or below the measurement limit reflect a measurement limit, not a matter of principle. The representative-value rule determines the table uniquely, but that is a convention, not a measurement result.

Existing patch tables were excluded from the process of deciding values. Specifically, procedures were defined and carried out such as not looking at existing tables, not writing values from memory, and verifying the tools with random patches. Where measurements disagreed, however, there were fields in which the operator chose the value. Regarding legality, only the following two claims are made: (1) the patch parameters were not ripped; and (2) ripped patch parameters were not directly referenced. No broader legal conclusion is claimed.

As secondary findings, the fractional part in the truncation of small sounds differed slightly from the model (for the YM2413B and YM2413-M, 0.1–0.2 LSB smaller than the model; for the YMF281, +0.56 LSB on the YMF281B-D and −0.06 LSB on the YMF281-D. With only one unit of each YMF281 variant, however, individual variation cannot be separated from the presence or absence of the B), among others.
During the measurements, phenomena seen on a single rig sometimes disappeared or changed in magnitude when the rig was changed. The key-on step on the built-in-patch side, common to all three chips, was initially taken to be a property of the chips, but it did not appear on a different rig with a different individual and turned out to be caused by the measurement rig (RE1). Distortion near zero volume and similar effects appeared on both rigs with different magnitudes. A small line absent from the model also appeared on both rigs, with different magnitudes. Some findings, such as the fractional part in the truncation of small sounds, remained across rigs. Measuring all chips on the same rig makes properties of the rig look like properties common to the chips. Claiming a phenomenon as chip behavior requires confirmation on a different rig or individual. This is another reason to publish the tools and procedure so that someone else can evaluate them on a different rig.


## 8. Limitations and Future Work

The VRC7 has not been measured on a real chip. The YM2413B values were verified on one YM2413B unit and one YM2413-M unit. One YMF281B-D unit and one YMF281-D unit were used, but some recordings do not distinguish them; the final evaluation and rhythm recordings used the YMF281B-D. The YM2423B-X was a single unit. With one unit of each variant, variant differences cannot be separated from individual variation. No listening evaluation was performed, so "match" in this document is a judgment based on waveform residuals. The procedure has not been verified end to end, and publishing and organizing the raw recordings and external dependencies remain future work.

## 9. Conclusion

By an estimation method centered on direct comparison of real-chip waveforms, we obtained, without using existing tables, acoustically equivalent user-patch representations of the built-in patches of OPLL-family FM sound chips and their representative values. By making equivalence classes explicit, using a representative-value rule, a one-step-shift sensitivity check, and re-evaluation over all blocks (a single F-number), we presented the validity and the limitations of the results together.

## References

1. Yamaha Corporation, “YM2413: OPLL (FM Operator Type-LL),” Catalog No. LSI-212413A2, 1996.
2. J. M. Chowning, “The Synthesis of Complex Audio Spectra by Means of Frequency Modulation,” J. Audio Eng. Soc., 21(7), 526–534, 1973.
3. A. Horner, J. Beauchamp, L. Haken, “Machine Tongues XVI: Genetic Algorithms and Their Application to FM Matching Synthesis,” Computer Music Journal, 17(4), 17–29, 1993.
4. R. Tabata, M. Iwaya, K. Kondo, “FM Parameter Estimation with Low-Order Rational Constraints on Wasserstein Loss Landscape,” Proc. DAFx26, pp. 298–303, 2026.
5. Z. Chen et al., “Sound2Synth: Interpreting Sound via FM Synthesizer Parameters Estimation,” Proc. IJCAI 2022, 4921–4928.
6. D. Viens, H. Lamontagne, “Copyright free OPLL(x) ROM patches,” plgDavid/misc GitHub Wiki, 2015–2016.
7. Nuke.YKT, “Nuked-OPLL: Cycle accurate Yamaha YM2413 and VRC7 emulator,” GitHub. The version used was commit 09fe0bc of the public NukedEngine repository, which includes Nuked-OPLL at commit 1269cf5.
8. M. Okazaki / Digital Sound Antiques, “emu2413,” GitHub.
9. A. Giles, “ymfm: BSD-licensed Yamaha FM sound cores,” GitHub.
10. Silicon Prawn, “vendor:yamaha:opl2,” siliconpr0n.org.
11. Project RE:birth, “SPFM Light,” https://ym2203.com/?p=542
12. v9938, “MSXPLAYer_GameAdapter (MGA),” GitHub, https://github.com/v9938/MSXPLAYer_GameAdapter
13. Lost Technology, “MSX SOUND ENHANCER rev.2 (MSE),” https://sites.google.com/site/lostechmsx/home/products/msx_sound_enhancer_rev2
14. Project RE:birth, “RE1-MB00 Ver.1.3,” https://web.archive.org/web/20150429132030/http://ym2203.com/rebirth/?p=231
15. Project RE:birth, “RE1-YM2413 (OPLL),” https://ym2203.com/?p=485
