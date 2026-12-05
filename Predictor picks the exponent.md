# The Predictor Picks the Exponent: Convergence-Time Scaling in Latent-Variable Prediction

**Bhavay Joshi**  
SRMIST  
bj4468@srmist.edu.in / bhavayjwork@gmail.com

https://github.com/BhavayJ-here/predictor-picks-exponent

DOI: [10.5281/zenodo.24864919](https://doi.org/10.5281/zenodo.24864919) · License: CC BY 4.0

## Abstract

We explored 50-state reversible Markov worlds with varying spectral gaps. Two encoders were trained to learn compatible representations under different predictor conditions, and we measured the number of optimisation steps required to reach 0.90 Procrustes alignment. The experiment was run on 12 worlds with 5 prediction horizons, resulting in 179 runs. The identity predictor had a gentle slope of approximately -0.80 (95%CI [-0.840, -0.747]). However, the one and two block residual MLP predictors showed a much steeper slope of -2.03 (95%CI [-2.250, -1.802]) and -2.11 (95%CI [-2.206, -1.995]) respectively. None of the 179 primary runs were censored. All models reached a terminal alignment of between 0.990 and 0.993. This suggests that there are two different scaling regimes. The very similar slopes of the two MLPs indicate that while adding the second block needs 5-20% fewer steps, the slope remains the same (changes by only -0.088 (95%CI [-0.227, 0.066])). However, when looking at diagnostics, the linear predictor only converged to an alignment of 0.90 in 8/12 worlds at the largest gap. It did not converge at all at the smaller gap it was run at, 0.53-0.56. Overall this indicates that the form of the predictor affects how much the convergence time increases when the eigengap decreases.

## 1 Introduction

In the platonic representation hypothesis (Huh et al., 2024), we train two networks on two views of the same world and they end up with similar representations, measuring that is called alignment; but getting them there costs training steps. To measure the alignment we use Procrustes alignment, which gives a score of 0 to 1 depending upon how close the alignment is (0 means no relation while 1 means full relation), we measure the optimization steps taken till the alignment reaches 0.90 (0.90 is the value we fix in advance as aligned; alignment continues to rise past 0.90, but the pair is already matched).

Each Markov world has a spectrum where some eigenmodes decay slowly and others quickly. We take the gap between the fourth and fifth eigenvalues (five clusters give four slow modes in between, and the fifth eigenvalue is the first fast one), Δ(g) = μ₄^g − μ₅^g, and call it the spectral gap, where g is the prediction horizon. Previous work in this area has found relationships between spectral gaps and computational efforts, where power iteration was roughly 1/gap (Golub and Van Loan, 2013), giving α ≈ 1, and whitened two-view estimation roughly 1/gap² (Ge et al., 2016; Gao et al., 2019), giving α ≈ 2. Having smaller gaps can require substantially more computation. These studies study a particular algorithm or estimator and investigate how their convergence changes when the spectral gap changes, but they don't ask what happens if we keep the world and learning objective fixed, but change the predictor architecture? Does the exponent itself change?

To answer this, we kept the Markov worlds the same and held the encoders fixed on the same training objective but changed the predictor from identity to one and two block MLPs (where a fixed predictor can be compared with learned predictors of one and two blocks) and checked whether scaling exponent alpha changes. We tested this all by controlling the 50-state Markov chain worlds having two encoders watching two views and three predictor arms across 5 horizons and 12 worlds and measured till the Procrustes alignment was at least 0.90 across 179 primary runs. We found 0.80 for the identity predictor, 2.03 for the one-block MLP and 2.11 for the two-block MLP. (α is minus the slope of log steps against log gap, so a steeper drop is a larger α)

The identity predictor had a gentle slope of -0.802 with 95% CI of [−0.840, −0.747]. The one block MLP predictor had a steep slope of -2.025 with 95% CI of [−2.250, −1.802] and similar results were with two block MLP predictor where the steep slope was of −2.113 with CI of [−2.206, −1.995], showcasing its slope was unchanged, differing by only −0.088 (95% CI [−0.227, 0.066]), while converging 5 to 20% faster than one block. This tells us that adding depth improves speed but doesn't help in clearly changing the scaling behaviour. With a separate diagnostic we found that a linear predictor reached 0.90 alignment in 8 of 12 worlds at the largest gap, but failed to reach it in any world at the smaller gap (came out 0.53 - 0.56). This shows that having a learned predictor does not necessarily produce the steep scaling behaviour observed with residual MLP predictors, as the linear predictor itself struggles to reach the measurement threshold. Despite these differences in convergence behaviour, all three primary predictor arms reached similar terminal alignment, between 0.990 and 0.993.

These results suggest that the predictor's form plays an important role in shaping convergence-time scaling, beyond the influence of the underlying data. However, our findings are limited to synthetic Markov worlds and a single training seed per arm, and require further validation on real-world data.

## 2 Setup/Methods

### 2.1 Worlds

To study the platonic representations, we needed to study the time taken for alignment to occur, and for that we needed a world which has a clear representation of how far apart slow and fast parts of those worlds are. This is where Markov chains were selected. They help study that interconnected world whose states mix over known timescales. We took 50 states of Markov chains and grouped them into 5 clusters of 10 giving every two states in the same cluster a weight drawn from [0.5, 1.0], and every two states in different clusters a weight drawn from a much smaller range.

Now we needed to not only get the transition matrix of this, but also get our eigenvalues real for a directly readable value spectrum, to solve that, we row-normalized the whole symmetric weight matrix to get the desired transition matrix P, because the symmetric weights give real eigenvalues and a reversible chain with a stationary distribution proportional to the row sum, which helps us get a split in timescales. We then set P ← 0.5I + 0.5P, so each step keeps half the mass at the current state.

### 2.2 Families and seeds

Through all of this setup, we were able to get only one slope, which cannot tell us whether the results we are getting are from how the chains are made or how the leaks were drawn by the world. Leaks are the weights that are between two clusters. A big leak makes the cluster mix fast, which makes the eigenvalues drop further below 1 and the decay fast, thus called the fast mode. The same is with slow mode, which gets the eigenvalue near 1 with a slow decay.

The main reason is that we had one world. To solve this, we built worlds of different kinds so that there can be more than one draw and then coupled them into two families with slow and fast modes. Family A was then given a single shared leak (drawn once per world from U(0, 0.04)). In family B however, each pair of clusters had its own leak (drawn once per world from U(0, 0.08)). This caused the 4 slow modes within family A to group together and those within family B to spread apart. Family B is the harder test of the same claim, which is why both are reported. In family B the leak matrix was also symmetrised, so the weight from cluster a to cluster b equals that from cluster b to cluster a and the chain remains reversible. This division causes the pairs to cross at differing speeds (both slow and fast) and so the spectrum is no longer simply ‘four nearly equal copies of one leak’. Within each family, there are 6 worlds (seeds 0-5). So in total, there are 12 worlds (A0-A5 and B0-B5).

### 2.3 The spectral gap

In section 2.2 there were four slow modes, determined by the leak values. We require a measure that helps us determine how separated the slow and fast sections of the chain are. For a given matrix P, each of its eigenvalues is associated to a particular pattern within the state distribution. Where an eigenvalue is near to 1 this pattern will persist for a large number of steps. On the other hand, if an eigenvalue is small, the pattern fades quickly. The stationary distribution has an associated eigenvalue of precisely 1, and as such is persistent forever.

There are five patterns, one for each cluster, and one of them is the stationary pattern, leaving us with four slow modes, which, once the eigenvalues are sorted in descending order, are labelled as μ₁ … μ₄. Once again, this number is not arbitrarily chosen but is determined as five clusters, so five clusters give four slow modes. Furthermore, this establishes the dimensionality of our representation as each encoder converts a state into K=4 values. The separation is the difference between the final slow mode and the initial fast mode, and it is measured after g steps: Δ(g) = μ₄^g − μ₅^g where "g" is how far ahead predictions are required to be made. Counting from the original list, with the stationary mode as the first, these are the fifth and sixth. Within world A0 the difference is 0.69, 0.56, 0.43, 0.32 and 0.24 for g = 4,8,12,16 and 20 respectively; across the six family-A worlds the gap spans 0.23-0.69. Within world B0 it is 0.67, 0.61, 0.53, 0.46 and 0.39 for g = 4, 6, 8, 10 and 12; across the six family-B worlds it spans 0.26-0.67.

Each of the twelve worlds exhibits the same decreasing trend as g increases. Varying the gap across the grid is what makes the slope fittable.

### 2.4 Why the gap is evaluated at the horizon

Whilst this definition above gives us information about the system, it does not explain why the gap is presented as a function of g. It is because the ‘task’ involves the model learning to project g steps into the future rather than just one and therefore it has to learn P^g and not just P. As previously described, the eigenvalues of P^g are equal to the eigenvalues of P to the power g. When we are powering the matrix here, it does not change the ordering of the spectrum but it does alter the spacing between them. Again the smaller of the two eigenvalues stays smaller. However, both become smaller and the smaller now becomes even smaller in comparison. This is the origin of the decrease in our gap, from 0.69 to 0.24; it is the same world, just analyzed using a greater number of steps.

As a result, the gap cannot be set independently of the horizon. Each run is trained with a constant horizon (g) and so each observes a gap dependent on what is present in its world at this horizon. For the twelve worlds and five horizons, the gap spans the ranges identified in 2.3. Since the horizon affects the spectrum, if we only looked at P then it would not be evident if it was the horizon, the gap or both that had caused the change.

Finally, we investigate the number of steps that each predictor arm must take for its two encoders to align, for each gap value.

### 2.5 Horizons

Section 2.4 expressed the gap in terms of horizons. It now needs to be decided which horizons are used. In order to create a gradient, the horizon must move sufficiently such that a change in gap is detectable. Consequently, each family is analyzed at 5 horizons. Family A runs at 4, 8, 12, 16 and 20. Here the gap reduces by a factor of 2.9 from 0.69 to 0.24. Family B runs at 4, 6, 8, 10 and 12. Due to its increased leakage, Family B has eigenvalues that are more distant from 1 and so these are reduced in magnitude more rapidly. Across the four horizon intervals, the gap falls by around 65% in world A0 and 42% in world B0. This makes Family B use smaller horizons, and its gaps range from 0.26 to 0.67 against 0.23 to 0.69 for Family A.

Whilst two points would define a line, they say nothing about its quality; five are needed to fit the slope and assess the fit. The upper limit is set by the problem. For large horizons, the desired state is almost unaffected by the initial state. Thus the grid is terminated prior to this stage.

As the two families are analyzed at different horizons, inter-family comparisons are in terms of gap rather than horizons. Horizon 4 in Family A and in Family B is not associated with the same gap.

### 2.6 How this differs from the usual two-view setup

The two views framework involves studying an estimator. We may be interested in aspects such as the number of iterations an algorithm needs, the number of samples taken by a method and also how the cost of an algorithm varies according to some notion of problem gap. This problem gap is often related to either the problem or to the algorithm.

However in this case it is related to the world as perceived at the horizon. The predictors are what vary and we intentionally vary their form.

Apart from the predictor itself, all other aspects (world, two-views and problem) are held constant across arms. Moreover, the training seed is also constant for all arms. For this reason, we are interested in an exponent, which depends on the predictor's form, rather than an algorithm-dependent running time.

Each state is embedded into a static random vector: 32 dimensions in one view, 48 in the other. Gaussian noise (σ = 0.1) is added. Two ReLU hidden layers of 128 units feed a linear output of 4 dimensions. Identity, a 4×4 weight matrix, or 1 or 2 residual blocks (4→64→4) ending in a zero initialised layer are used as predictors. Single and double residual blocks are denoted mlp_res and mlp_res2. Prediction error, plus λ=10 multiplied by a ‘whitening’ penalty, is reduced using Adam optimisation (learning rate 1e-3) on batches of 512. Embeddings are whitened on 25 states and then Procrustes rotated. The other 25 states are used to compute the score 1 − MSE/8 every 100 steps.

## 3 Results

### 3.1 What is being fitted

For each of the runs, we measure when the two encoders achieve a Procrustes value of 0.90. This is done for each world/horizon/arm combination. There are therefore 179 primary runs (180 arm-world-horizon slots, less one duplicated A0 record after its one-block horizons were relabelled one step up). For these runs, there is just one training seed and none are censored.

Log scales are used for both the step and Δ(g) values as a power law will linearise. If the step value is proportional to Δ to the power −α then taking the log of both sides will result in a linear relationship between log(step) and log(Δ), where the gradient is -α.

Each world has its own intercept and each arm its own gradient, shared by all twelve worlds, so the gradient shows how steps vary with the gap inside a world rather than how worlds differ from each other. The 95% confidence limits are calculated by bootstrapping the 12 worlds 2 000 times. Here the world, not the run, is resampled.

### 3.2 Slopes by arm

The slope is the exponent α in steps ≈ Δ^−α, so −0.8 means training time grows slowly as the gap shrinks and −2.0 means it grows much faster.

| arm | slope | 95% CI | per-world range |
|---|---|---|---|
| identity | −0.802 | [−0.840, −0.747] | −0.95 to −0.54 |
| mlp_res | −2.025 | [−2.250, −1.802] | −2.66 to −1.44 |
| mlp_res2 | −2.113 | [−2.206, −1.995] | −2.34 to −1.73 |

Slope of training steps against the spectral gap, per arm. Intervals are 95% bootstrap over the twelve worlds.

With no learned predictor the slope is −0.802. Both residual predictors land near −2, about two and a half times steeper, and their intervals overlap almost completely.

### 3.3 Steps against the gap

![Figure 1](https://raw.githubusercontent.com/BhavayJ-here/predictor-picks-exponent/main/speed_eigengap.png)

A log-log least-squares fit (0.90 alignment) was used with each point representing a run. Each line is one arm's fit within a family, and has the gradient indicated by the legend. Summary gradients together with 95% bootstrap confidence intervals for the 12 worlds are shown on the right.

Figure 1 separates the data for both families. Each point is representative of a run. Here the x-axis is the world gap and the y-axis is the number of steps taken to achieve a 0.90 alignment. Across all world gaps, family A has an identity arm which is between 800 and 4,200 steps. Both residual arms increase from ~4x10³ to ~5x10⁴ as the gap drops from 0.69 to 0.24. Family B exhibits analogous behaviour but for a narrower gap range. The third panel illustrates summary gradients and their confidence intervals.

### 3.4 The contrast between arms

Whilst the gradient of a line is less important than the arm difference, adding the residual block moves the gradient by −1.220 [−1.436, −1.015]. Likewise the second block moves it by −1.308 [−1.402, −1.196]. Again both of these are fully negative. Contrast of second and first blocks equals −0.088 [−0.227, +0.066]. As this includes zero, there is no evidence to suggest that extra depth influences the exponent in these runs.

| Contrast | Difference | 95% CI |
|---|---|---|
| mlp_res − identity | −1.220 | [−1.436, −1.015] |
| mlp_res2 − identity | −1.308 | [−1.402, −1.196] |
| mlp_res2 − mlp_res | −0.088 | [−0.227, +0.066] |

Paired differences between arm slopes, with 95% bootstrap intervals over the twelve worlds

The end point for all three arms is similar (between 0.990 and 0.993), so it is not a question of good or bad encoder alignment but rather one of differing numbers of steps.

### 3.5 The analysis criteria

To prevent post-hoc selection of slopes, the criteria P1 to P3 and the diagnostic P4 were written down before the final analysis. A0 was inspected before these criteria were written, so the confirmatory set is the 11 worlds A1-A5 and B0-B5; the table uses all 12, and dropping A0 leaves P1-P3 passing. For each row the rule, the value the runs produced and whether it passed are shown.

| | Criterion | Value | Verdict |
|---|---|---|---|
| P1 | identity CI overlaps [−1.2, −0.8] | −0.802 [−0.840, −0.747] | pass |
| P2 | residuals ∈ [−2.6, −1.6]; ≥ 0.7 steeper than identity | −2.025, −2.113; −1.220 [−1.436, −1.015] | pass |
| P3 | &#124;Δslope&#124; < 0.7; ratio ∈ (0.67, 1.5) | −0.088 [−0.227, +0.066]; 0.80-0.95 | pass |
| P4 | linear: most worlds at the largest gap, materially fewer at the next | 8/12 at g = 4; 2/12 at the next; 0/12 at g = 8 | descriptive |

Criteria and the values computed from the 179 primary runs; P4 uses the 30 linear diagnostic runs and is excluded from the verdict.

They all pass. The identity interval overlaps its window. Both remaining arms are also within their windows and clear the −0.70 threshold. Depth is inside its limits as well: the slope moves by −0.088 and the cost ratio stays between 0.80 and 0.95.

### 3.6 Per-family check

Grouping done on the family maintains the order. Family A has gradients of -0.836, -2.140 and -2.181. Family B has -0.717, -1.752 and -1.940. Neither family changes rank and the residuals stay close. Each family also has a different horizon and gap ranges, therefore the extent to which family A differs from family B cannot be compared. However, the order can be compared.

## 4 Diagnostics

### 4.1 The linear arm fails at small gaps

A linear arm is used in place of the residual block. As in every arm, one predictor is learned. It converges only at the largest gaps. For 8 out of 12 worlds (3/6 in family A and 5/6 in family B) it attains 0.90 at the maximum gap. For 2 out of 12 worlds (2/6 in family B when g = 6, 0/6 in family A when g = 8), it achieves this at the following horizon. And for none of the 12 worlds is 0.90 attained at g=8. Family A and B attain their best final alignments of 0.743 and 0.795 respectively at g = 8. No experiments were conducted beyond g=8.

| family | g | gap | worlds | reached 0.90 | best alignment |
|---|---|---|---|---|---|
| A | 4 | 0.690 | 6 | 3 | 0.992 |
| A | 8 | 0.563 | 6 | 0 | 0.743 |
| B | 4 | 0.669 | 6 | 5 | 0.993 |
| B | 6 | 0.611 | 6 | 2 | 0.992 |
| B | 8 | 0.532 | 6 | 0 | 0.795 |

Above is the table showing the worlds in order of gap. Worlds with a gap of around 0.69 tend to align but those around 0.53 never do. Also when the arm fails it plateaus below 0.90 instead of approaching this value.

Increased training time doesn't resolve the issue. The model was trained for 150k steps using whitening weights λ of 10, 100 and 1000. Training would halt if there was less than 5e-4 improvement in 2000 steps. 13 of 15 trainings never reached 0.90 within the 150k budget. For λ = 10, the arm continues to not reach 0.90 at A0. It ends at 0.690 (g=4) and 0.735 (g=8). For λ≥100 however, the arm degrades and finishes within the range -0.515 to +0.011.

Neither extended training duration nor increased whitening successfully addresses the plateau. Increasing λ changes the objective itself, so the λ sweep cannot isolate the cause. We are unable to determine why the linear arm has issues. We cannot attribute it to model capacity and the arm does not affect the pre-specified assessment.

### 4.2 What the intervals do not include

The second block accelerates the arm, but maintains the gradient. The mlp_res2 arm completes 0.80 to 0.95 of the steps of mlp_res; thus it is 5-20% quicker. On average it is 12% quicker. The difference in gradients compared to mlp_res is -0.088 [-0.227, +0.066]. As this range includes 0, there is no evidence of a difference.

These confidence intervals are across worlds and so do not reflect seed to seed differences. Two worlds (A1 and A5) were rerun with a second seed. This provides 5 world-arm combinations for comparison. The gradient altered by up to a maximum of 0.505 and by a median of 0.349 across the five complete pairs; the censored sixth pair moved by 0.987 on its four converged horizons. This is larger than the half-width of the confidence intervals so they understate the uncertainty. They should therefore ideally be read as lower bounds. One run failed. The mlp_res2 arm for world A5, g=20 could not optimise for the second seed. Thus 1 of 30 trainings failed. The ‘no censoring’ comment refers to the 179 primary trainings only and not all pipeline trainings.

## 5 Related Work

The identity arm has a near 0.8 gradient. Power iteration and related procedures require an amount of time which is Θ(1/gap) to learn a subspace. Likewise, the mixing time of a Markov chain depends on its spectral gap (Levin et al., 2009) and a predictor fitted to a fixed rule cannot beat either. So the approximately -0.8 gradient is consistent with the pipeline measuring what it is meant to, rather than novel information.

As predicted by canonical correlation analysis, iterative methods for CCA have linear convergence in the ratio of eigenvalues, so the number of required iterations is proportional to 1/ρ (Ge et al., 2016). The sample complexity for stochastic CCA is expressed using the singular value gap Δ of the whitened cross covariance. Subspace error and square error scale inversely with Δ and Δ² (Gao et al., 2019). Going from inverse gap to inverse square gap is the usual perturbation argument. The sine of the angle between the approximated and true subspaces is less than or equal to ||E|| / gap (Davis and Kahan, 1970; Wedin, 1972). Applying square loss then provides a square error bound. This almost works. However, it does not extend to the linear arm. An appropriately whitened linear function approximates population level CCA, and so should exhibit the sharpest gradient. Unfortunately, it is this arm which under-performs. Whilst the literature on alignment focuses on error in learnt representations, spectral contrastive learning and augmentation graph research expresses this error in relation to a spectral gap (HaoChen et al., 2021). The Platonic Representation Hypothesis suggests that representations tend to a common form and specifies the number of samples required to achieve this (Balestriero and LeCun, 2026). Further, eigengap can be used to approximate the dimension of the subspace that can be recovered (Dhinagar et al., 2026). Again, these results concern the final state of the representation, not the number of optimisation steps needed to reach this. In our case, all arms share the same final state, within [0.990, 0.993]. Variation is only seen in the time taken to arrive here. Thus, this paper is concerned with examining within a single world, with one objective and one final state, how the exponent is determined by the type of predictor. None of the above results pertain to a scenario in which the predictor type varies within a given objective.

## 6 Limitations

The main thing we wanted was the exponent, not only the sign. We considered that five horizons were sufficient in a line with an interval and that one seed per world was enough as we were using the world as the replicating entity. However this was not correct. Regenerating A1 and A5 with a second seed resulted in a change in slope of 0.35 (median) and 0.51 (worst of the five complete pairs; the censored sixth moved by 0.99). This is larger than the half-width of the quoted interval. Hence we quoted intervals smaller than the variation in the un-sampled region. Further, we analysed alignment in blocks of 100 and selected a cut off value of 0.90. Step counts are therefore multiples of 100. Re-creating the 15 identity runs of family C in 25 step blocks resulted in a slope shift of 0.03. This is not large and so the grid is not driving results. Nevertheless, it does act as verification. Again, the ordering is maintained, although specific values are not. Whilst we associated the exponent with a world and not a specific chain, we created two families in order to test it. Apart from differing levels of coupling and leakage, these are identical. Thus, however convincing, concordance between families is not strong support for our findings. The third family, which was only coupled to neighbours, kept the relative slopes. However, it identified -0.509 for the identity arm, which lay outside our pre-determined range. With such limited scope for fitting, it is impossible to distinguish whether a different exponent or poor identification is responsible. Furthermore, encoders are of constant size and are trained using the actual future state. Therefore, predicted targets are not addressed here. As discussed in 2.4, we wished for the horizon to relate to the gap. This is indeed the case but it also means there is no disassociation between the horizon and the gap in our analyses.

Surprisingly, the linear arm behaved in the reverse manner to anticipated. As mentioned, a whitened linear transformation equates to CCA in the population limit. Consequently, we also thought this arm to be the steepest. Instead, it is the arm that ceases functioning. We allocated five times greater resources to this in case the flat section represented patience and also we varied the whitening if it was due to conditioning. Neither of these interventions proved successful. Moreover, λ values of 100 or more caused instability. We are unable to analyze the source of this issue. Likewise, we have not labelled this a capacity limitation as this would entail narrative, rather than descriptive, analysis. Hence, this is the aspect of our investigation that we would most desire to understand.

## 7 Conclusion

Given an identical world, we wished to determine the number of training steps that must happen for two encoders to agree, where controlling the difficulty of a world is achieved through the spectral gap. This quantifies how rapidly the world loses information relating to increasing time separation. When the gap is large, the world will have a poor memory and therefore distant states will be largely independent. Conversely, if the gap is smaller then the world has good memory and so the two perspectives remain associated even when separated by great time intervals. This is costly however and the exponent quantifies the level of cost.

Time scales with the inverse of the gap to the power of α (T ∝ gap^−α). Therefore, if α is 1 then reducing the gap by ½ increases the time by 2. For α of 2, it is increased by 4. We estimated α for each arm:

| Predictor | α | Steps when the gap halves |
|---|---|---|
| No learned predictor | 0.80 | 1.7× |
| One residual block | 2.03 | 4.1× |
| Two residual blocks | 2.11 | 4.3× |

Again, the predictor has no effect on the rate at which a world loses information, but does affect the cost of this.

As previously mentioned, the world, dual view, objective and seed were all kept constant and only the predictor was altered. Consequently, variation in α cannot be attributed to the data. Rather, it arises from the set of functions to which the predictor may belong. With a static predictor, only the functionality of the classical iteration is achieved. However, the residual block fundamentally alters the relationship.

Getting a second residual block only had a small impact. It raised α by 0.088, again within a range which includes zero. Step reduction was achieved by between 5-20% and on average was 12%. All arms converge with a similar value, between 0.990 and 0.993. Variance occurs purely in the time required for this to happen. Therefore, it is the duration of the convergence process which is of interest, rather than the level of convergence.

The linear arm is unusual. Being the most basic learned predictor (merely a matrix), according to the classical approach to dual perspective analysis (CCA) such a linear transformation should exhibit the greatest scaling behaviour. Yet the reverse occurred. It converged for 8/12 worlds at the easiest horizon but failed to do so for any worlds when the gap reduced to 0.53-0.56. Neither additional training nor increased whitening helped. Rather than being a capacity limitation, we have encountered an unexplained flat region.

The exponent is not universal. Merely altering the space of functions to which the predictor belongs (and keeping the world and objective unchanged), can cause the power law governing convergence to vary by a factor of 2.5. Thus, research that analyses the predictor as part of the architecture can derive a distinct power law from identical data.

## 8 References

Balestriero and LeCun (2026). Proving and Improving the Platonic Representation Hypothesis with JEPAs. arXiv:2610.39302.

Davis and Kahan (1970). The rotation of eigenvectors by a perturbation. III. SIAM Journal on Numerical Analysis, 7(1), 1–46.

Dhinagar et al. (2026). Anchoring the Eigengap: Cross-Modal Spectral Stabilization for Sample-Efficient Representation Learning. arXiv:2605.08764.

Gao et al. (2019). Stochastic Canonical Correlation Analysis. Journal of Machine Learning Research, 20(65), 1–44.

Ge et al. (2016). Efficient Algorithms for Large-scale Generalized Eigenvector Computation and Canonical Correlation Analysis. Proceedings of ICML, PMLR 48.

Golub and Van Loan (2013). Matrix Computations. Johns Hopkins University Press, 4th edition.

HaoChen et al. (2021). Provable Guarantees for Self-Supervised Deep Learning with Spectral Contrastive Loss. Advances in Neural Information Processing Systems 34.

Huh et al. (2024). The Platonic Representation Hypothesis. Proceedings of ICML, PMLR 235.

Levin et al. (2009). Markov Chains and Mixing Times. American Mathematical Society.

Wedin (1972). Perturbation bounds in connection with singular value decomposition. BIT Numerical Mathematics, 12(1), 99–111.
