# Personality lexicon (curated) — review document

Generated from `pipeline/lexicon_curated.json` by `pipeline/lexicon_doc.py`; edit the JSON, re-run the generator and `09_curated_lexicon.py`.

Curated personality lexicon (2026-11-02). Bipolar facets of temperament and behaviour only: no moral judgement (evil/righteous), no appearance, body, age, status or plot words (those are structured or image features). Each pole lists descriptor adjectives; a negated clause about one pole credits the opposite pole. Edit freely: this file is the one place where the trait vocabulary is controlled.

## Facets

Each facet is bipolar. A character's facet score is the mean z-score of the high-pole words minus the mean of the low-pole words (0 = corpus average). A negated clause about one pole credits the other pole.

### warmth

How the character treats people close to them: caring, tender and affectionate versus cold, distant or harsh. The emotional temperature of their relationships, not their morality.

- **High pole** (warm, kind, doting): warm, kind, caring, affectionate, gentle, compassionate, tender, nurturing, doting, considerate, sweet, friendly, soft-hearted, tsundere
- **Low pole** (cold, aloof, blunt): cold, aloof, distant, indifferent, callous, uncaring, detached, unfriendly, standoffish, frosty, harsh, blunt, tsundere

### sociability

Appetite for company and talk: outgoing and chatty versus shy, quiet and withdrawn. The dandere axis lives here.

- **High pole** (outgoing, talkative, bubbly): outgoing, sociable, talkative, chatty, extroverted, gregarious, lively, bubbly, boisterous, loud
- **Low pole** (shy, quiet, reserved): shy, quiet, reserved, introverted, timid, withdrawn, bashful, soft-spoken, taciturn, antisocial, solitary, dandere

### energy

Activity level: hyperactive, restless and enthusiastic versus lethargic, sleepy or apathetic. The genki axis.

- **High pole** (energetic, hyperactive): energetic, hyperactive, spirited, exuberant, restless, peppy, vigorous, excitable, enthusiastic
- **Low pole** (lethargic, apathetic): lethargic, sluggish, sleepy, listless, apathetic, unmotivated, languid, idle

### cheerfulness

Baseline mood: sunny, optimistic and carefree versus gloomy, cynical or brooding.

- **High pole** (cheerful, optimistic): cheerful, upbeat, optimistic, jovial, happy-go-lucky, sunny, carefree, hopeful, positive, joyful, deredere, genki
- **Low pole** (gloomy, cynical): gloomy, melancholic, pessimistic, cynical, brooding, depressed, morose, sullen, downcast, despairing

### dominance

Assertiveness in social situations: bossy, commanding and demanding versus meek, submissive and obedient. Himedere/kamidere high, undere low. Hypothesis wording targets behaviour towards people (bossing others around vs deferring), not strength or skill, which the NLI model otherwise reads as dominance.

- **High pole** (bossy and domineering, orders other people around): assertive, confident, bold, domineering, bossy, commanding, authoritative, forceful, pushy, demanding, imposing
- **Low pole** (submissive and meek, does what others tell them to do): submissive, meek, passive, obedient, docile, compliant, deferential, timorous, subservient, yielding, timid, gives up easily, immediately gives up, unwilling to fight, pushover, doormat, spineless, easily pushed around, cannot say no, can't say no, pushed around, steps back, step back whenever

### temper

Reactivity to provocation: hot-tempered, snappy, aggressive versus calm, patient and composed. The harsh half of tsundere is high temper; kuudere is low.

- **High pole** (hot-tempered, aggressive): hot-tempered, short-tempered, irritable, quick-tempered, hotheaded, snappy, grumpy, cranky, moody, temperamental, aggressive, violent, belligerent, hostile, prickly, tsundere, delinquent, former delinquent, ex-delinquent, gang member, yankee, yanki, sukeban, banchou, thug, brawler, picks fights, street fighter, hoodlum, ruffian
- **Low pole** (calm, patient): calm, composed, patient, level-headed, even-tempered, serene, placid, mellow, unflappable, easygoing, tranquil, composure, keeps his cool, keeps her cool, cool-headed

### expressiveness

How much emotion shows on the surface: dramatic, passionate and animated versus stoic, deadpan and expressionless. Kuudere/dandere are low.

- **High pole** (expressive, dramatic): expressive, dramatic, theatrical, passionate, sentimental, demonstrative, animated, very emotional, highly emotional, overly emotional, extremely emotional, openly emotional, quite emotional, emotional outburst, emotional outbursts, gets emotional, emotional person, emotional girl, emotional boy, emotional wreck, wears his heart on his sleeve, wears her heart on her sleeve, easily moved to tears
- **Low pole** (stoic, deadpan): stoic, expressionless, deadpan, emotionless, impassive, unemotional, reserved, poker-faced, unexpressive, monotone, kuudere, composed, composure, collected, unreadable, poker face, cool and collected

### anxiety

Fearfulness and insecurity: nervous, cowardly, self-conscious versus brave, daring and self-assured.

- **High pole** (anxious, cowardly): anxious, nervous, fearful, insecure, cowardly, jumpy, skittish, panicky, self-conscious, timid, dandere, worrywart, a worrier, constantly worried, worries about everything, easily flustered, easily frightened, lack of self-confidence, lacks self-confidence, lacking self-confidence, lack of confidence, lacks confidence, lacking confidence, low self-esteem, no self-confidence, self-doubt, cries easily, easily brought to tears, flustered
- **Low pole** (fearless, brave): fearless, brave, courageous, daring, intrepid, unflinching, self-assured, secure, undaunted, plucky

### mischief

Playful or scheming manipulation: teasing, sly, smug and sarcastic versus earnest, sincere and straightforward. Sadodere draws on this.

- **High pole** (mischievous, sly, smug): mischievous, playful, teasing, cheeky, impish, sly, cunning, manipulative, scheming, smug, sarcastic, snarky, trickster-like
- **Low pole** (earnest, sincere): earnest, sincere, straightforward, guileless, serious-minded, candid, artless, forthright, literal-minded

### diligence

Work ethic and self-discipline: studious, meticulous, responsible versus lazy, sloppy and negligent.

- **High pole** (diligent, meticulous): diligent, hardworking, disciplined, studious, responsible, meticulous, perfectionist, dutiful, industrious, conscientious, organized, punctual
- **Low pole** (lazy, careless): lazy, careless, irresponsible, sloppy, slacker, negligent, procrastinating, undisciplined, unreliable, messy, disorganized

### wit

Practical intelligence and perceptiveness: clever, analytical and sharp versus clueless, naive, ditzy. The bakadere axis is the low pole. Not academic status (that is a structured fact).

- **High pole** (clever, perceptive): intelligent, clever, analytical, strategic, sharp-witted, quick-witted, knowledgeable, brilliant, perceptive, shrewd, resourceful, observant
- **Low pole** (clueless, ditzy): dim-witted, clueless, airheaded, naive, gullible, ditzy, absent-minded, slow-witted, dense, oblivious, scatterbrained, simple-minded, bakadere, airhead

### pride

Self-regard: arrogant, vain, condescending versus humble and modest.

- **High pole** (arrogant, haughty): proud, arrogant, haughty, vain, narcissistic, boastful, conceited, egotistical, cocky, self-important, snobbish, condescending, himedere, oujidere, kamidere, young lady, wealthy family, rich family, ojou-sama, ojousama, selfish
- **Low pole** (humble, modest): humble, modest, self-deprecating, unassuming, unpretentious, self-effacing, down-to-earth

### competitiveness

Drive to win and get ahead: ambitious, relentless, tenacious versus content, laid-back, unambitious. Replaces the old 'powerful/undefeated' vertex, which was about outcomes rather than disposition.

- **High pole** (competitive, driven): competitive, ambitious, driven, determined, rivalrous, relentless, tenacious, zealous, hungry for victory, striving
- **Low pole** (unambitious, content): unambitious, content, laid-back, complacent, indifferent to winning, unbothered, aimless

### attachment

Intensity of attachment to a loved one: clingy, possessive, jealous, devoted versus independent and emotionally distant. Yandere and undere are high; the sweet half of tsundere draws on it.

- **High pole** (clingy, possessive, devoted): clingy, possessive, jealous, obsessive, devoted, overprotective, dependent, needy, smothering, infatuated, lovesick, tsundere, yandere, sticks to, clings to, follows him around, follows her around, attached to, glued to, never leaves his side, never leaves her side, sits on his lap, sits on her lap, massive fan, huge fan, biggest fan, devoted fan, fangirl, fanboy, obsessed with, idolizes, idolises, worships
- **Low pole** (independent, unattached): independent, self-reliant, unattached, aloof in love, emotionally distant, free-spirited, noncommittal

### flirtation

Romantic forwardness: flirtatious, seductive, openly romantic versus prudish, chaste or oblivious to romance. Lewd or sexual preoccupation is its own facet (lewdness).

- **High pole** (flirtatious, seductive): flirtatious, seductive, coquettish, romantic, sensual, teasingly suggestive, amorous
- **Low pole** (prudish, oblivious to romance): prudish, chaste, uninterested in romance, awkward around romance, oblivious to romance, bashful about love

### stubbornness

Resistance to changing course: headstrong, defiant, uncompromising versus flexible, agreeable, cooperative.

- **High pole** (stubborn, defiant): stubborn, headstrong, obstinate, willful, pig-headed, inflexible, uncompromising, contrary, defiant, rebellious
- **Low pole** (flexible, agreeable): flexible, accommodating, agreeable, easily persuaded, adaptable, cooperative, open-minded, pliable

### maturity

Emotional maturity relative to expectation: level-headed and wise versus childish, bratty, spoiled. Independent of age in years (which is a structured fact).

- **High pole** (mature, sensible): mature, level-headed, grown-up, wise, responsible beyond her years, sensible, composed, worldly, young lady, wealthy family, well-mannered, refined, ladylike, ojou-sama, ojousama
- **Low pole** (childish, bratty): childish, immature, childlike, petulant, spoiled, bratty, whiny, tantrum-prone, juvenile, mascot, like a pet, treated like a child, childlike innocence, kakapo, needs constant looking after

### eccentricity

Oddness: quirky, bizarre, delusional (chuunibyou), flamboyant versus ordinary, conventional, grounded.

- **High pole** (eccentric, delusional): eccentric, weird, quirky, odd, bizarre, delusional, chuunibyou, flamboyant, unpredictable, whimsical, zany, offbeat
- **Low pole** (ordinary, conventional): ordinary, conventional, normal, plain, sensible, down-to-earth, predictable, unremarkable, grounded

### openness of feelings

Honesty about one's own feelings: frank, open, wears heart on sleeve versus secretive, guarded, in denial about feelings (the 'tsun' in tsundere). Also covers mysterious/enigmatic presentation.

- **High pole** (frank, open): honest about feelings, open, transparent, frank, outspoken, direct, candid about emotions, wears her heart on her sleeve
- **Low pole** (secretive, in denial): secretive, mysterious, enigmatic, guarded, evasive, tight-lipped, in denial about feelings, hides true feelings, dishonest about feelings, tsun, tsundere

### cruelty

Willingness to hurt: sadistic, ruthless, vindictive versus merciful, lenient, harmless. Kept because sadodere and yandere are defined by it; it describes behaviour toward others, not a moral verdict.

- **High pole** (cruel, sadistic): cruel, sadistic, ruthless, merciless, brutal, vicious, spiteful, vindictive, cold-blooded, bloodthirsty, savage, yandere, without mercy, mercilessly, ruthlessly, shows no mercy, no mercy, shows no remorse
- **Low pole** (merciful, lenient): merciful, forgiving, soft on others, lenient, tender-hearted, gentle with others, harmless, mild-mannered

### loyalty

Steadfastness toward friends and allies: protective, dependable, self-sacrificing versus fickle, opportunistic, two-faced.

- **High pole** (loyal, protective): loyal, faithful, devoted to friends, protective, steadfast, dependable, supportive, selfless toward friends, self-sacrificing
- **Low pole** (fickle, treacherous): disloyal, fickle, treacherous, opportunistic, self-serving, backstabbing, two-faced, unfaithful

### lewdness

Sexual preoccupation and perversion: lecherous, pervy, peeping or groping, lewd jokes, obsessed with sex or bodies, ecchi antics versus innocent, pure-minded, embarrassed by or disgusted with anything lewd. Distinct from flirtation (romantic forwardness) and from the rating of the show: a character can be in an adult show and be innocent.

- **High pole** (perverted or lewd: lecherous, dirty-minded, into erotic games, dirty jokes or fanservice): perverted, lecherous, pervy, lewd, lustful, horny, a pervert, peeping on others, groping, obsessed with sex, obsessed with breasts, makes lewd jokes, sexually aggressive, dirty-minded, ogles, ero, closet pervert, plays eroge, loves H-games, reads porn, makes dirty jokes, sexually suggestive, ecchi, teases sexually, fanservice character, exposes himself, exposes herself, shameless, gropes, peeps, sexually curious, fantasises about sex, lewd thoughts, perverted thoughts, pervert, perv, peeping, lecher, sex maniac, sex-crazed, skirt-chaser
- **Low pole** (innocent and pure-minded about anything sexual): innocent, pure-minded, chaste, prudish, naive about sex, embarrassed by lewdness, disgusted by perverts, sexually inexperienced, modest, shy about her body, shy about his body

### otaku

Otaku-ness (runs parallel to temperament): obsessive fandom for anime, manga, games, idols or figures; speaks in references, versus no interest in such hobbies.

- **High pole** (an otaku obsessed with anime, manga, video games or idols): otaku, anime otaku, obsessed with anime, obsessed with manga, obsessed with video games, hardcore gamer, fujoshi, idol fan, collects figures, cosplayer, hikikomori, loves eroge, plays galge, quotes anime constantly, nerd
- **Low pole** (uninterested in anime, manga, games or nerdy hobbies): uninterested in anime, has no nerdy hobbies, normal interests, dislikes nerdy things, riajuu, outdoorsy

### chuunibyou

Chuunibyou (runs parallel to temperament): acts out a grand fantasy persona, believes in hidden powers, sealed arms or dark pasts, strikes dramatic poses and invents names, versus grounded and realistic.

- **High pole** (a chuunibyou who acts out a fantasy persona and believes in hidden powers): chuunibyou, eighth-grader syndrome, delusions of grandeur, believes she has special powers, believes he has special powers, dramatic fantasy persona, eyepatch sealing a power, invents dramatic names, lives in a fantasy world, poses dramatically, claims to be a dark sorcerer, speaks in grandiose fantasy terms
- **Low pole** (grounded, realistic and embarrassed by fantasy delusions): grounded, realistic, down-to-earth, embarrassed by chuunibyou, matter-of-fact, no imagination

### laziness

Laziness: avoids effort, slacks off, puts things off, lazes around, versus hardworking and eager to act. Distinct from low energy (lethargy) and from carelessness.

- **High pole** (lazy, a slacker who avoids effort and lazes around): lazy, slacker, lazes around, skips work, puts everything off, couch potato, does the bare minimum, loafs around, slothful, can't be bothered, avoids effort, sleeps instead of working
- **Low pole** (hardworking, industrious and eager to act): hardworking, industrious, eager to work, tireless, workaholic, can't sit still, always busy

### ponkotsu

Ponkotsu: lovably useless; clumsy, accident-prone, unlucky, frail or sickly, hopeless at everyday things and in need of looking after, versus capable and reliable. Related to but distinct from low wit: a ponkotsu can be smart and still a walking disaster.

- **High pole** (a clumsy, accident-prone, unlucky or sickly ponkotsu who needs looking after): clumsy, accident-prone, dojikko, trips over everything, unlucky, breaks things, hopeless at everyday tasks, needs looking after, sickly, frail, often injured, useless in an endearing way, ponkotsu, a walking disaster, prone to mishaps, cursed with bad luck, falls ill easily, klutz, looking after, lacks caution, gets into accidents, frequent mishaps, bad luck, hit by a car
- **Low pole** (capable, reliable and handles everyday life well): capable, competent, reliable, handles everything well, dependable, sure-footed, healthy and robust, never makes mistakes

### sleepiness

Sleepiness: drowsy, always tired or napping, half-closed eyes, dark circles, versus alert and wide awake. Low energy splits into cool composure and this sleepy or sickly pattern, which the eyes often show.

- **High pole** (sleepy, drowsy, always tired or napping): sleepy, drowsy, always tired, naps constantly, dozes off, half-asleep, sleepy-looking eyes, dark circles under the eyes, yawns constantly, narcoleptic, sleeps in class, falls asleep anywhere, heavy-lidded eyes
- **Low pole** (alert, wide awake and never tired): alert, wide awake, early riser, never tired, full of energy in the morning, light sleeper

### smugness

Smugness: self-satisfied, condescending, teasing superiority, smirks at others, versus humble and modest.

- **High pole** (smug, self-satisfied and condescending): smug, self-satisfied, condescending, smirks, gloats, looks down on others, superior attitude, full of herself, full of himself, mocking superiority, fully aware of her own charm, fully aware of his own charm, mesugaki, taunts others, insufferably confident, fully aware of it, fully aware of her charm, fully aware of his charm, aware of how cute, knows how cute, calculated to charm, weaponizes cuteness, plays up her cuteness, plays up his cuteness, acts cute on purpose, provocative, teasingly superior, talks down to, brat
- **Low pole** (humble, modest and unassuming): humble, modest, self-effacing, unassuming, never boasts, down to earth

## Dere types (defined on the facets)

Fandom dere types expressed on facet POLE EVIDENCES: 'warmth+' is the evidence for the warm pole, 'warmth-' for the cold pole; both can be high for one character (that tension is what tsundere is). A term may name a layer: 'surface:warmth-' uses only evidence tagged as surface behaviour (appears, acts, at first glance, the part before 'despite'/'but'), 'inner:warmth+' only evidence tagged as the true self (deep down, secretly, actually, the part after 'despite'/'but'); an unprefixed term uses all evidence. A type's score is the mean of its terms per group, groups combined by geometric mean. A type may give per-group aggregation in 'aggs': 'mean' (how many of the group's terms hold) or 'max' (any one of them).

- **tsundere**: Harsh and closed on the surface, warm and attached underneath. The two warmth poles sit in opposite groups, so the score needs evidence for BOTH cold and warm behaviour (the tension that defines the type); temper+ and openness_of_feelings- carry the surface, attachment+ the inside. Layer-tagged evidence (surface/inner) is shown on the radar but no longer required, because the lexical layer tagger covers few sentences. Terms: {temper+, openness_of_feelings-, warmth-} AND {warmth+, attachment+}
- **yandere**: Obsessive love that turns cruel: attachment+ (possessive, obsessive, devoted) AND cruelty+, geometric mean. 2026-11-10: with temper+ as an alternative every tsundere (attachment + temper by definition) scored yandere 0.8; the old plain mean of three let attachment alone give 0.33. Terms: {attachment+} AND {cruelty+}
- **kuudere**: Cool and closed: stoic / calm core (mean of expressiveness-, temper-) AND a closed or cold side (sociability-, openness_of_feelings- or warmth-), EXCLUDING the hot-tempered, the energetic and the sleepy / lazy (a '!' term is 1 when that pole is absent). 2026-11-10: with energy- in the second group every calm, sleepy character was a kuudere (Meme Bashame, Nanako Kuroi). 2026-11-11: also excluding the timid (dominance-): a weak-willed quiet character is a dandere, not a kuudere (Bertolt Hoover, Ayano Minegishi). Terms: {expressiveness-, temper-} AND {sociability-, openness_of_feelings-, warmth-} AND {!temper+, !energy+, !sleepiness+, !laziness+, !dominance-}
- **dandere**: Quiet and shy from anxiety: sociability- AND anxiety+ (the nervousness is what separates dandere from kuudere), with expressiveness- and dominance- as support. Terms: {sociability-, anxiety+} AND {expressiveness-, dominance-}
- **deredere**: Openly sweet, affectionate and cheerful with everyone: warmth+, cheerfulness+, sociability+, flirtation+. Terms: {warmth+, cheerfulness+, sociability+, flirtation+}
- **bakadere**: Lovable airhead: wit- AND any of cheerful, energetic or ponkotsu (a lazy airhead like Meme Bashame still counts). Terms: {wit-} AND {cheerfulness+, energy+, ponkotsu+}
- **himedere**: Princess attitude: demands to be treated as royalty: pride+, dominance+, maturity−. Terms: {pride+, dominance+, maturity-}
- **kamidere**: God complex: pride+, dominance+, competitiveness+. Terms: {pride+, dominance+, competitiveness+}
- **sadodere**: Enjoys teasing and tormenting the love interest: cruelty+, mischief+, dominance+. Terms: {cruelty+, mischief+, dominance+}
- **undere**: Says yes to everything the loved one wants: dominance−, attachment+, stubbornness−. Terms: {dominance-, attachment+, stubbornness-}
- **genki**: High-energy, loud and cheerful: energy+, sociability+, cheerfulness+. Terms: {energy+, sociability+, cheerfulness+}
- **oujidere/ojou**: Refined, proud and composed upper-class bearing: pride+, maturity+, diligence+. Terms: {pride+, maturity+, diligence+}
- **ponkotsu**: Lovably useless: ponkotsu+ (clumsy, accident-prone, sickly, needs looking after) AND a childlike or sleepy supporting pattern (wit-, maturity-, sleepiness+, laziness+). Related to bakadere but about mishaps and frailty rather than cheer and energy. Terms: {ponkotsu+} AND {wit-, maturity-, sleepiness+, laziness+}
- **mesugaki**: Bratty, teasing superiority aimed at the viewer or the lead: smugness+ (self-aware, provocative, taunting) AND a teasing or childish streak (mischief+, flirtation+, maturity-). cruelty+ was removed 2026-11-10: with it every proud villain scored mesugaki 1.0 (Vegeta, Piccolo). The loli/shota profile combines this with a young design or age (Tan Otori is the acceptance test). A '!' term is an exclusion (1 at evidence <= 0.5, 0 at >= 0.9, agg min): a brat teases from weakness; one who dominates or is cruel (Beerus) is not one. temper+ is not excluded: brats throw tantrums (Koshi's delinquent temper). 2026-11-11: also excluding the cold and the joyless (warmth-, cheerfulness-): a brat teases playfully; a cold, calculating taunter (Kenny Ackerman) is a kamidere. Terms: {smugness+} AND {mischief+, flirtation+, maturity-} AND {!dominance+, !cruelty+, !warmth-, !cheerfulness-}
- **tennen**: Natural airhead / free spirit (tennen boke): eccentricity+ (acts in unexpected ways, odd tastes, lives by her own logic) AND a carefree supporting pattern (cheerfulness+, stubbornness-, anxiety-, maturity-). Added 2026-11-10 for Noko Shikanoko, whose carefree deer-logic fitted no dere type; Konata also scores it, which the reviewer should check. 2026-11-11: anxiety- dropped from the supporting pattern: fearlessness is not carefreeness (Mike Zacharias, one bizarre habit plus composure, scored tennen 0.93). Terms: {eccentricity+} AND {cheerfulness+, stubbornness-, maturity-}
- **chuunibyou**: Eighth-grader syndrome: chuunibyou+ (delusions of hidden powers, invented persona, dramatic poses) AND the supporting pattern that carries it (eccentricity+, anxiety+, attachment+, sociability-). Added 2026-11-10: Rikka's archetype had no type, so her archetype realisation was measured against tsundere (0.49). Terms: {chuunibyou+} AND {eccentricity+, anxiety+, attachment+, sociability-}

## Tracked outside the lexicon

Tracked deliberately as structured or image features, never as personality traits.

- Structured from bios: height_cm; gender; age in years; school stage and year; within-cast age rank (share of cast-mates with known age who are younger); seniority role words (older/younger sibling, senpai/kouhai, mentor, child/parent role)
- Image design features: hair colour and style; eye shape and colour; expression; body type; pose (from the WD tagger facets and the per-part DINOv2 / CCIP embeddings)
- Excluded on purpose: moral judgements (evil, righteous, corrupt, noble, innocent, wicked ...); plot outcomes (dead, deceased, fatal); narrative status (titular, primary, protagonist); appearance adjectives inside the trait vocabulary (they are image/structured features)
