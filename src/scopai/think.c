/* Fast simulator behind think.py, which compiles it on first use.
 *
 * The same rules and the same network as engine.py and ppo.py; tests/test_think.py
 * checks that they agree. Cards are 0-39, where[] is 0-3 for a hand, 4 for the table,
 * 5 and 6 for the piles of the two teams. There is no global state, so several
 * threads can work at once.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define FEATURES 538 /* size of ppo.actor_features */
#define MAX_WIDTH 2048
#define MAX_MOVES 128
enum { LAY, SINGLE, SUM, ACE };
enum { TABLE = 4, PILE = 5 };

typedef struct {
    int32_t width;
    /* first layer by input; second and third by output */
    const float *w1, *b1, *w2, *b2, *w3, *b3, *card, *takes, *kind;
} Net;

typedef struct { int32_t card, kind; uint64_t takes; } Move;
typedef struct { int8_t where[40], played[40]; int leader, t, scopas[2], last; } State;

static uint64_t next_random(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double uniform(uint64_t *s) { return (double)(next_random(s) >> 11) / 9007199254740992.0; }

static int rank_of(int c) { return c % 10 + 1; }
static int seat_of(const State *s) { return (s->leader + s->t) & 3; }

static void begin(State *s, const int8_t *hands, int leader) {
    memcpy(s->where, hands, 40);
    memset(s->played, -1, 40);
    s->leader = leader;
    s->t = s->scopas[0] = s->scopas[1] = 0;
    s->last = -1;
}

/* every set of two or more table cards that adds up to `left` */
static void sums(const int *table, int n, int i, int left, int size, uint64_t set, int card, Move *out, int *count) {
    if (!left) {
        if (size > 1) out[(*count)++] = (Move){card, SUM, set};
        return;
    }
    for (; i < n; i++)
        if (rank_of(table[i]) <= left)
            sums(table, n, i + 1, left - rank_of(table[i]), size + 1, set | 1ull << table[i], card, out, count);
}

static int legal_moves(const State *s, Move *out) {
    int me = seat_of(s), count = 0, table[40], n = 0;
    uint64_t all = 0;
    for (int c = 0; c < 40; c++)
        if (s->where[c] == TABLE) table[n++] = c, all |= 1ull << c;
    for (int c = 0; c < 40; c++) {
        if (s->where[c] != me) continue;
        int before = count;
        if (rank_of(c) == 1) { out[count++] = (Move){c, ACE, all}; continue; }
        for (int i = 0; i < n; i++)
            if (rank_of(table[i]) == rank_of(c)) out[count++] = (Move){c, SINGLE, 1ull << table[i]};
        if (count == before) sums(table, n, 0, rank_of(c), 0, 0, c, out, &count);
        if (count == before) out[count++] = (Move){c, LAY, 0};
    }
    return count;
}

static void step(State *s, Move m) {
    int team = seat_of(s) & 1, captures = m.kind != LAY, last_play = s->t == 39, left = 0;
    for (int c = 0; c < 40; c++)
        if (m.takes >> c & 1) s->where[c] = PILE + team;
    s->where[m.card] = captures ? PILE + team : TABLE;
    if (captures) s->last = team;
    for (int c = 0; c < 40; c++) left |= s->where[c] == TABLE;
    if (captures && m.kind != ACE && !left && !last_play) s->scopas[team]++;
    if (last_play && left)
        for (int c = 0; c < 40; c++)
            if (s->where[c] == TABLE) s->where[c] = PILE + s->last;
    s->played[s->t++] = m.card;
}

/* points of team 0 minus team 1 */
static int score(const State *s) {
    static const int value[11] = {0, 16, 12, 13, 14, 15, 18, 21, 10, 10, 10};
    int cards[2] = {0}, denari[2] = {0}, primiera[2] = {0}, total[2];
    for (int k = 0; k < 2; k++) {
        int best[4] = {0}, run = 0;
        for (int c = 0; c < 40; c++)
            if (s->where[c] == PILE + k) {
                cards[k]++;
                denari[k] += c >= 30;
                if (value[rank_of(c)] > best[c / 10]) best[c / 10] = value[rank_of(c)];
            }
        if (best[0] && best[1] && best[2] && best[3]) primiera[k] = best[0] + best[1] + best[2] + best[3];
        while (run < 10 && s->where[30 + run] == PILE + k) run++;
        total[k] = s->scopas[k] + (s->where[36] == PILE + k) + (run >= 3 ? run : 0);
    }
    for (int k = 0; k < 2; k++)
        total[k] += (cards[k] > cards[1 - k]) + (denari[k] > denari[1 - k]) + (primiera[k] > primiera[1 - k]);
    return total[0] - total[1];
}

static float dot(const float *a, const float *b, int n) {
    float x = 0;
    for (int i = 0; i < n; i++) x += a[i] * b[i];
    return x;
}
static void add(float *h, const float *row, float x, int n) {
    for (int i = 0; i < n; i++) h[i] += x * row[i];
}

/* chance that the network gives to each legal move of the player to move */
static void chances(const Net *net, const State *s, const Move *moves, int count, float *p) {
    int n = net->width, me = seat_of(s), team = me & 1;
    float h[MAX_WIDTH], g[MAX_WIDTH];
    memcpy(h, net->b1, n * sizeof(float));
#define ON(feature, x) add(h, net->w1 + (feature) * n, x, n)
    for (int c = 0; c < 40; c++) { /* hand, table, piles, unseen */
        int w = s->where[c];
        ON((w == me ? 0 : w < TABLE ? 160 : w == TABLE ? 40 : w - PILE == team ? 80 : 120) + c, 1);
    }
    for (int i = 0; i < s->t; i++) ON(200 + 40 * ((s->leader + i - me) & 3) + s->played[i], 1);
    for (int i = 0; i < 4 && i < s->t; i++) ON(360 + 40 * i + s->played[s->t - 1 - i], 1);
    ON(520, s->scopas[team] / 5.0f);
    ON(521, s->scopas[1 - team] / 5.0f);
    if (s->last >= 0) ON(522 + (s->last != team), 1);
    ON(524 + s->t / 4, 1);
    ON(534 + s->t % 4, 1);
#undef ON
    for (int i = 0; i < n; i++) h[i] = h[i] > 0 ? h[i] : 0;
    for (int o = 0; o < n; o++) {
        float x = dot(net->w2 + o * n, h, n) + net->b2[o];
        g[o] = x > 0 ? x : 0;
    }
    for (int o = 0; o < n; o++) h[o] = dot(net->w3 + o * n, g, n) + net->b3[o];

    float takes[40], best = -1e30f, sum = 0;
    uint64_t done = 0;
    for (int m = 0; m < count; m++) {
        if (m && moves[m].card == moves[m - 1].card && moves[m].kind == moves[m - 1].kind) p[m] = p[m - 1];
        else p[m] = dot(net->card + moves[m].card * n, h, n) + dot(net->kind + moves[m].kind * n, h, n);
    }
    for (int m = 0; m < count; m++) {
        if (moves[m].kind != ACE)
            for (int c = 0; c < 40; c++)
                if (moves[m].takes >> c & 1) {
                    if (!(done >> c & 1)) takes[c] = dot(net->takes + c * n, h, n), done |= 1ull << c;
                    p[m] += takes[c];
                }
        if (p[m] > best) best = p[m];
    }
    for (int m = 0; m < count; m++) sum += p[m] = expf(p[m] - best);
    for (int m = 0; m < count; m++) p[m] /= sum;
}

/* How people play: a small model fitted to saved games, see people.py. It scores each
 * move by a few plain features and the network's opinion. seats[i] is 1 for a person. */
#define PERSON_FEATURES 13
typedef struct { const float *weights, *worth; int8_t seats[4]; } People;

static const double LOG_FACTORIAL[41] = {
    0.000000000, 0.000000000, 0.693147181, 1.791759469, 3.178053830, 4.787491743, 6.579251212,
    8.525161361, 10.604602903, 12.801827480, 15.104412573, 17.502307846, 19.987214496, 22.552163853,
    25.191221183, 27.899271384, 30.671860106, 33.505073450, 36.395445208, 39.339884187, 42.335616461,
    45.380138898, 48.471181352, 51.606675568, 54.784729398, 58.003605223, 61.261701761, 64.557538627,
    67.889743137, 71.257038967, 74.658236349, 78.092223553, 81.557959456, 85.054467018, 88.580827542,
    92.136175604, 95.719694542, 99.330612455, 102.968198615, 106.631760261, 110.320639715};
static double log_choose(int n, int k) { return LOG_FACTORIAL[n] - LOG_FACTORIAL[k] - LOG_FACTORIAL[n - k]; }

/* p: chances that the network gives; x[count][PERSON_FEATURES]: in the order of people.FEATURES */
static void describe(const float *value, const State *s, const Move *moves, int count, const float *p, float *x) {
    int me = seat_of(s), unseen = 0, next = 10, of_rank[11] = {0}, held[11] = {0};
    uint64_t table = 0;
    for (int c = 0; c < 40; c++) {
        if (s->where[c] == TABLE) table |= 1ull << c;
        else if (s->where[c] == me) held[rank_of(c)]++;
        else if (s->where[c] < TABLE) unseen++, of_rank[rank_of(c)]++;
    }
    for (int i = 0; i < s->t; i++) next -= ((s->leader + i - me) & 3) == 1;
    for (int m = 0; m < count; m++, x += PERSON_FEATURES) {
        int c = moves[m].card, kind = moves[m].kind, captures = kind != LAY, taken = 0, denari = captures && c >= 30, total = 0;
        uint64_t left = captures ? table & ~moves[m].takes : table | 1ull << c;
        float worth = captures ? value[c] : 0, risk = 0;
        for (int i = 0; i < 40; i++) {
            if (moves[m].takes >> i & 1) taken++, denari += i >= 30, worth += value[i];
            if (left >> i & 1) total += rank_of(i);
        }
        int scopa = captures && kind != ACE && !left && s->t < 39;
        if (total >= 2 && total <= 10 && s->t < 38 && of_rank[total]) { /* players.scopa_risk */
            int rest = unseen - of_rank[total];
            risk = 1 - (rest >= next ? exp(log_choose(rest, next) - log_choose(unseen, next)) : 0);
        }
        const float row[PERSON_FEATURES] = {
            logf(p[m] > 1e-4f ? p[m] : 1e-4f), worth / 5 + 2 * scopa, risk, kind == SINGLE || kind == SUM, taken / 3.0f,
            scopa, kind == ACE, kind == ACE && !table, !captures && held[rank_of(c)] > 1, denari,
            (moves[m].takes >> 36 & 1) || (c == 36 && captures), total > 0 && total <= 10, rank_of(c) / 10.0f};
        memcpy(x, row, sizeof row);
    }
}

static void player_chances(const Net *net, const People *people, const State *s, const Move *moves, int count, float *p) {
    float x[MAX_MOVES * PERSON_FEATURES], best = -1e30f, sum = 0;
    chances(net, s, moves, count, p);
    if (!people->seats[seat_of(s)]) return;
    describe(people->worth, s, moves, count, p, x);
    for (int m = 0; m < count; m++) {
        p[m] = dot(people->weights, x + m * PERSON_FEATURES, PERSON_FEATURES);
        if (p[m] > best) best = p[m];
    }
    for (int m = 0; m < count; m++) sum += p[m] = expf(p[m] - best);
    for (int m = 0; m < count; m++) p[m] /= sum;
}

/* Legal moves after `t` moves, the network's chances, and what people.py needs to know
 * about each move; also the points once the deal is over. */
int options(const Net *net, const float *worth, const int8_t *hands, int leader, int t, const Move *past, Move *out,
            float *p, float *features, int *points) {
    State s;
    begin(&s, hands, leader);
    for (int i = 0; i < t; i++) step(&s, past[i]);
    *points = score(&s);
    int count = t < 40 ? legal_moves(&s, out) : 0;
    if (count) {
        chances(net, &s, out, count, p);
        describe(worth, &s, out, count, p, features);
    }
    return count;
}

static int valid_deal(const int8_t *hands) { /* engine.valid_deal */
    for (int seat = 0; seat < 4; seat++) {
        int figure = 0, denaro = 0, four = 0, held[11] = {0};
        for (int c = 0; c < 40; c++)
            if (hands[c] == seat) figure |= rank_of(c) >= 8, denaro |= c >= 30, four |= ++held[rank_of(c)] == 4;
        if (!figure || !denaro || four) return 0;
    }
    return 1;
}

/* Guess who was dealt the hidden cards, `count` times. known[c] is the seat that was
 * dealt card c, or -1 if `me` cannot know. weight: log chance that the others play as
 * they did; `slack` is how often each seat is expected to do something else. */
void guess(const Net *net, const People *people, const int8_t *known, int me, int leader, int t, const Move *past, const float *slack,
           uint64_t seed, int count, int8_t *hands, double *weight) {
    int hidden[40], owner[40], n = 0, need[4] = {10, 10, 10, 10};
    double top = -1e30;
    for (int c = 0; c < 40; c++) {
        if (known[c] < 0) hidden[n++] = c;
        else need[known[c]]--;
    }
    for (int seat = 0, k = 0; seat < 4; seat++)
        for (int i = 0; i < need[seat]; i++) owner[k++] = seat;
    for (int g = 0; g < count; g++) {
        int8_t *h = hands + 40 * g;
        memcpy(h, known, 40);
        do {
            for (int i = n - 1; i > 0; i--) {
                int j = next_random(&seed) % (i + 1), x = owner[i];
                owner[i] = owner[j], owner[j] = x;
            }
            for (int i = 0; i < n; i++) h[hidden[i]] = owner[i];
        } while (!valid_deal(h));
        State s;
        double sum = 0;
        begin(&s, h, leader);
        for (int i = 0; i < t; i++) {
            int seat = seat_of(&s);
            if (seat != me) {
                Move moves[MAX_MOVES];
                float p[MAX_MOVES], x = 0;
                int m = legal_moves(&s, moves);
                if (m > 1) {
                    player_chances(net, people, &s, moves, m, p);
                    for (int j = 0; j < m; j++)
                        if (moves[j].card == past[i].card && moves[j].takes == past[i].takes) x = p[j];
                    sum += log((1 - slack[seat]) * x + slack[seat] / m + 1e-9);
                }
                if (sum < top - 14) { sum = -1e6; break; } /* too unlikely to matter */
            }
            step(&s, past[i]);
        }
        weight[g] = sum;
        if (sum > top) top = sum;
    }
}

/* Play every option to the end, once for each of `count` guessed deals.
 * points[count][n]: result for the team of the player to move. */
void play_out(const Net *net, const People *people, const int8_t *hands, int leader, int t, const Move *past, const Move *first, int n,
              uint64_t seed, int count, float *points) {
    for (int g = 0; g < count; g++) {
        State start;
        begin(&start, hands + 40 * g, leader);
        for (int i = 0; i < t; i++) step(&start, past[i]);
        int sign = seat_of(&start) & 1 ? -1 : 1;
        for (int o = 0; o < n; o++) {
            State s = start;
            step(&s, first[o]);
            while (s.t < 40) {
                Move moves[MAX_MOVES];
                float p[MAX_MOVES];
                int m = legal_moves(&s, moves), pick = 0;
                if (m > 1) {
                    player_chances(net, people, &s, moves, m, p);
                    double u = uniform(&seed);
                    for (pick = 0; pick < m - 1; pick++)
                        if ((u -= p[pick]) < 0) break;
                }
                step(&s, moves[pick]);
            }
            points[g * n + o] = sign * score(&s);
        }
    }
}
