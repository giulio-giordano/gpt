# Costruiamo GPT da zero — Appunti con approfondimenti (Andrej Karpathy)

> Appunti basati sulla lezione di Karpathy *"Let's build GPT: from scratch, in code, spelled out"*.
> Fonte: [frank-1150 — Build GPT (Karpathy)](https://frank-1150.github.io/learning-ai-technical/machine-learning/build-gpt-karpathy/)
> Codice: repository GitHub `karpathy/ng-video-lecture` e notebook Google Colab della lezione.
>
> I riquadri **🔍 Approfondimento** spiegano i calcoli passo per passo e il **perché** di ogni scelta.

---

## Indice

0. [Cosa stiamo costruendo](#0-cosa-stiamo-costruendo)
1. [Tokenizzazione a caratteri](#1-tokenizzazione-a-caratteri)
2. [Preparare i dati: train/val e batch](#2-preparare-i-dati-trainval-e-batch)
3. [Modello di base: Bigram](#3-modello-di-base-bigram)
4. [Fare la media della storia](#4-fare-la-media-della-storia)
5. [Self-attention a una testa](#5-self-attention-a-una-testa)
6. [Multi-head attention](#6-multi-head-attention)
7. [Rete feed-forward](#7-rete-feed-forward)
8. [Blocco Transformer](#8-blocco-transformer)
9. [Il modello GPT completo](#9-il-modello-gpt-completo)
10. [Addestramento](#10-addestramento)
11. [Iperparametri e conteggio dei parametri](#11-iperparametri-e-conteggio-dei-parametri)
12. [Punti chiave](#12-punti-chiave)

---

## 0. Cosa stiamo costruendo

- Un **modello linguistico a livello di carattere**, addestrato sulle opere complete di Shakespeare (circa 1 MB di testo).
- **Compito:** dati i caratteri precedenti, prevedere il carattere successivo.
- **Modello finale:** un GPT con circa **10,8 milioni di parametri**.
- **Idea centrale:** GPT è un **decoder Transformer**. Lo costruiamo un pezzo alla volta, partendo da un semplice modello Bigram.

### Percorso di costruzione

```
Tokenizzazione a caratteri
   → Modello Bigram (baseline)
   → Media della storia (bag of words)
   → Self-attention a una testa
   → Attention con scaling (scaled dot-product)
   → Multi-head attention
   → Rete feed-forward
   → Blocco Transformer
   → GPT completo a 6 strati
```

### Notazione usata in tutto il documento

| Simbolo | Significato | Valore finale |
|---|---|---|
| `B` | batch size, sequenze elaborate in parallelo | 64 |
| `T` | lunghezza della sequenza (al massimo `block_size`) | 256 |
| `C` | numero di canali = `n_embd`, dimensione dei vettori | 384 |
| `V` | `vocab_size`, numero di simboli distinti | 65 |
| `hs` | `head_size`, dimensione di una testa di attention | 64 |

---

## 1. Tokenizzazione a caratteri

Il testo di Shakespeare contiene **65 caratteri distinti** (lettere maiuscole e minuscole, punteggiatura, spazio, a capo). A ogni carattere si assegna un intero:

```python
chars = sorted(set(text))
vocab_size = len(chars)                      # 65

stoi = {ch: i for i, ch in enumerate(chars)} # carattere → intero
itos = {i: ch for i, ch in enumerate(chars)} # intero → carattere

encode = lambda s: [stoi[c] for c in s]      # "hi" → [46, 47]
decode = lambda l: ''.join(itos[i] for i in l)
```

> ### 🔍 Approfondimento — Perché i caratteri e non le parole?
>
> C'è un **compromesso tra dimensione del vocabolario e lunghezza della sequenza**:
>
> | Tokenizer | Vocabolario | Token per "Hello world" | Pro | Contro |
> |---|---|---|---|---|
> | Caratteri | 65 | 11 | semplicissimo, nessun token sconosciuto | sequenze lunghe, il modello deve imparare l'ortografia |
> | BPE (GPT-2/3) | ~50.000 | ~2 | sequenze corte, più "significato" per token | tabella di embedding enorme, tokenizer complesso |
>
> Il costo dell'attention cresce come **T²** (vedi §5), quindi sequenze più corte permettono di vedere più testo a parità di calcolo. Per una lezione didattica però la semplicità del tokenizer a caratteri vale di più.

---

## 2. Preparare i dati: train/val e batch

```python
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]     # 90% train, 10% validazione

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))   # B posizioni casuali
    x = torch.stack([d[i     : i+block_size]   for i in ix]) # (B, T)
    y = torch.stack([d[i+1   : i+block_size+1] for i in ix]) # (B, T) spostato di 1
    return x, y
```

> ### 🔍 Approfondimento — Perché `y` è `x` spostato di una posizione?
>
> Prendiamo il frammento `"First"` con `block_size = 4`:
>
> ```
> x = [F, i, r, s]
> y = [i, r, s, t]
> ```
>
> Da un solo frammento si ottengono **4 esempi di addestramento**, uno per ogni lunghezza di contesto:
>
> | contesto | target |
> |---|---|
> | `F` | `i` |
> | `F i` | `r` |
> | `F i r` | `s` |
> | `F i r s` | `t` |
>
> Questo ha due vantaggi:
> 1. **Efficienza:** un batch `(B, T)` contiene in realtà `B × T` esempi (64 × 256 = 16.384 previsioni per passo).
> 2. **Robustezza:** il modello impara a prevedere con contesti di **ogni** lunghezza da 1 a `block_size`, e questo serve in generazione, quando si parte da un contesto quasi vuoto.
>
> **Perché un set di validazione?** Il modello vede solo il 90% dei dati. Se la loss di train scende mentre quella di validazione sale, il modello sta **memorizzando** (overfitting) invece di generalizzare.

---

## 3. Modello di base: Bigram

Il modello più semplice possibile: prevede il carattere successivo guardando **solo il carattere corrente**. Tutto il modello è una tabella `V × V`: la riga *i* contiene i punteggi (logit) del carattere che segue *i*.

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)        # (B, T, V)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                    # solo l'ultima posizione
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
```

> ### 🔍 Approfondimento — Dai logit alle probabilità: la softmax
>
> I logit sono numeri reali qualsiasi. La **softmax** li trasforma in una distribuzione di probabilità:
>
> $$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
>
> **Perché proprio l'esponenziale?**
> - rende tutto **positivo** (le probabilità non possono essere negative);
> - conserva l'**ordine** (logit più alto → probabilità più alta);
> - dividendo per la somma, i valori **sommano a 1**;
> - è derivabile ovunque, quindi va bene per il gradient descent.
>
> Esempio: `softmax([1, 2, 3]) = [0.09, 0.24, 0.67]`

> ### 🔍 Approfondimento — La cross-entropy loss
>
> Per ogni posizione, la loss è il **logaritmo negativo della probabilità assegnata al carattere corretto**:
>
> $$\mathcal{L} = -\log p_{\text{corretto}}$$
>
> - Se il modello dà probabilità 1 al carattere giusto: −log(1) = **0**, cioè perfetto.
> - Se dà probabilità 0.01: −log(0.01) ≈ **4.6**, cioè una penalità alta.
>
> Il logaritmo punisce molto le previsioni **sicure ma sbagliate**.
>
> **Quale loss aspettarsi all'inizio?** Con pesi casuali, il modello dovrebbe dare più o meno la stessa probabilità a tutti i 65 caratteri:
>
> $$\mathcal{L}_{\text{iniziale}} \approx -\ln\left(\tfrac{1}{65}\right) = \ln 65 \approx 4.17$$
>
> È un **controllo di sanità** molto utile: se la loss iniziale è molto più alta di 4.17, l'inizializzazione è sbagliata (il modello è "sicuro di sé" a caso).
>
> **Perché il `.view(B*T, C)`?** `F.cross_entropy` di PyTorch vuole i logit nella forma `(N, C)` e i target nella forma `(N,)`. Le `B × T` previsioni vengono quindi "srotolate" in un'unica lista.
>
> **Perplessità:** `exp(loss)` dice tra quante scelte equiprobabili il modello sta "esitando". Con loss 4.17 la perplessità è 65, cioè il modello tira a indovinare tra tutti i caratteri.

> ### 🔍 Approfondimento — Perché `multinomial` e non `argmax`?
>
> - `argmax` sceglie sempre il carattere più probabile: il risultato è deterministico e cade spesso in **loop ripetitivi** ("the the the…").
> - `multinomial` **campiona** dalla distribuzione: un carattere con probabilità 0.2 viene scelto il 20% delle volte. Il testo prodotto è più vario e naturale.

**Limite del Bigram:** ignora tutto il contesto precedente. Nella frase "To be or not to b", per prevedere il carattere dopo `b` usa solo la `b`. I token non "si parlano", ed è proprio questo il problema che risolvono i passaggi successivi.

---

## 4. Fare la media della storia

**Obiettivo:** far sì che ogni token usi le informazioni dei token **precedenti**, mai di quelli successivi (altrimenti in addestramento "sbircerebbe" la risposta).

Il modo più semplice di raccogliere informazioni dal passato è **farne la media**.

### Versione 1 — ciclo ingenuo (bag of words)

```python
xbow = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        xbow[b, t] = x[b, :t+1].mean(0)    # media dei vettori 0..t
```

Funziona, ma usa cicli Python e su GPU è lentissimo.

### Versione 2 — il trucco della matrice triangolare

```python
tril = torch.tril(torch.ones(T, T))
wei = tril / tril.sum(1, keepdim=True)     # ogni riga somma a 1
xbow = wei @ x                             # (T, T) @ (B, T, C) → (B, T, C)
```

> ### 🔍 Approfondimento — Perché una moltiplicazione di matrici fa la media?
>
> Con `T = 3`:
>
> ```
> tril =            wei (normalizzata per righe) =
> [1, 0, 0]         [1,   0,   0  ]
> [1, 1, 0]   →     [1/2, 1/2, 0  ]
> [1, 1, 1]         [1/3, 1/3, 1/3]
> ```
>
> Se `x` ha righe `x₀, x₁, x₂`, il prodotto `wei @ x` dà:
>
> ```
> riga 0:  1·x₀                       = x₀
> riga 1:  ½·x₀ + ½·x₁                = media(x₀, x₁)
> riga 2:  ⅓·x₀ + ⅓·x₁ + ⅓·x₂         = media(x₀, x₁, x₂)
> ```
>
> Ogni riga di `wei` dice **quanto pesa ogni token passato** per la posizione corrente. Gli **zeri sopra la diagonale** escludono il futuro.
>
> **Perché è meglio del ciclo?** La moltiplicazione di matrici è l'operazione più ottimizzata in assoluto sulle GPU. PyTorch la esegue in parallelo su tutte le posizioni e su tutto il batch (con il broadcasting: `(T,T) @ (B,T,C)` applica la stessa `wei` a ognuno dei `B` esempi).

### Versione 3 — con la softmax (la forma usata dall'attention)

```python
wei = torch.zeros((T, T))
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)
xbow = wei @ x
```

> ### 🔍 Approfondimento — Perché `-inf` e softmax danno lo stesso risultato?
>
> Riga 1, prima della softmax: `[0, 0, -inf]`
>
> - `e⁰ = 1`, `e⁰ = 1`, `e^(-∞) = 0`
> - somma = 2 → softmax = `[1/2, 1/2, 0]`
>
> Sono esattamente i pesi della media. **Perché complicarsi la vita così?** Perché adesso gli zeri iniziali possono essere sostituiti da **punteggi qualsiasi**, calcolati dai dati. La softmax li trasforma comunque in pesi positivi che sommano a 1, e il `-inf` garantisce che il futuro abbia peso esattamente 0, qualunque sia il punteggio.
>
> Il futuro va messo a `-inf` **prima** della softmax e non a 0 dopo, perché altrimenti i pesi rimasti non sommerebbero più a 1.

**Punto chiave:** la maschera triangolare impone la **causalità**: la posizione `t` vede solo `0 … t`. Questa è l'essenza della **masked attention**. Per ora però i pesi sono **uniformi** (ogni token passato conta allo stesso modo). L'attention li renderà **appresi e dipendenti dai dati**.

---

## 5. Self-attention a una testa

### L'idea

Non tutti i token passati sono ugualmente utili. Se sto per scrivere la vocale di una parola, mi interessano soprattutto le consonanti appena precedenti, non un carattere di tre righe fa. L'attention permette a ogni token di **decidere a chi dare peso** in base al contenuto.

Ogni token produce tre vettori tramite strati lineari **senza bias**:

| Vettore | Intuizione |
|---|---|
| **Query (Q)** | "Cosa sto cercando?" |
| **Key (K)** | "Cosa contengo / cosa offro?" |
| **Value (V)** | "Cosa comunico a chi mi presta attenzione." |

### I passaggi

1. **Affinità:** `Q · Kᵀ` → forma `(B, T, T)`
2. **Scaling:** si divide per `√d_k` (con `d_k = head_size`)
3. **Maschera causale:** le posizioni future diventano `-inf`
4. **Softmax** sull'ultima dimensione → pesi di attention
5. **Aggregazione:** si moltiplicano i pesi per **V**

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

```python
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                        # (B, T, hs)
        q = self.query(x)                                      # (B, T, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5    # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)                                      # (B, T, hs)
        return wei @ v                                         # (B, T, hs)
```

> ### 🔍 Approfondimento — Perché il prodotto scalare misura l'"affinità"?
>
> Il prodotto scalare tra due vettori è
>
> $$q \cdot k = \sum_{i=1}^{d_k} q_i k_i = \|q\|\,\|k\|\cos\theta$$
>
> - è **grande e positivo** se i vettori puntano nella stessa direzione: la query "trova" quello che cerca nella key;
> - è **vicino a 0** se sono ortogonali, cioè non correlati;
> - è **negativo** se puntano in direzioni opposte.
>
> La rete impara le matrici `W_Q` e `W_K` in modo che le query di un token si allineino con le key dei token che gli servono.
>
> **Le forme del calcolo:**
> ```
> q:              (B, T, 64)
> k.transpose:    (B, 64, T)
> q @ kᵀ:         (B, T, T)   ← elemento [t, s] = affinità tra il token t e il token s
> ```

> ### 🔍 Approfondimento — Perché Q, K e V sono separati?
>
> Si potrebbe usare `x · xᵀ` direttamente, ma:
> 1. **Asimmetria:** "cosa cerco" e "cosa offro" sono cose diverse. Il token `t` può essere molto interessato a `s` senza che `s` sia interessato a `t`. Con `x · xᵀ` la matrice sarebbe simmetrica.
> 2. **Value separato:** il modo in cui un token viene **trovato** (key) è diverso da **ciò che trasmette** (value). Una key può dire "sono una vocale" mentre il value trasmette informazioni utili su quale vocale sia e in che contesto.
> 3. **Dimensione ridotta:** le proiezioni portano da 384 a 64 dimensioni, uno "spazio di confronto" più piccolo e specializzato.
>
> **Perché `bias=False`?** È una scelta di semplicità seguita nella lezione e in molte implementazioni. Un bias sulle key, per esempio, aggiungerebbe a tutti i punteggi di una riga una costante che la softmax ignora, quindi ha poco effetto.

> ### 🔍 Approfondimento — Perché dividere per √d_k? (il calcolo)
>
> Supponiamo che le componenti di `q` e `k` siano indipendenti, con media 0 e varianza 1.
>
> - Ogni prodotto `qᵢkᵢ` ha media 0 e varianza 1.
> - Il prodotto scalare è la **somma di d_k** di questi termini indipendenti, quindi:
>
> $$\text{Var}(q \cdot k) = d_k \quad\Rightarrow\quad \text{deviazione standard} = \sqrt{d_k}$$
>
> Con `d_k = 64` i punteggi hanno deviazione standard **8**. Dividendo per `√64 = 8`, la varianza torna a **1**.
>
> **Perché la varianza è importante? Perché la softmax "satura".**
>
> | Punteggi | Softmax | |
> |---|---|---|
> | `[1, 2, 3]` | `[0.09, 0.24, 0.67]` | distribuzione morbida ✅ |
> | `[8, 16, 24]` (×8) | `[0.0000001, 0.0003, 0.9997]` | quasi one-hot ❌ |
>
> Con punteggi grandi la softmax diventa quasi **one-hot**: ogni token guarda **un solo** altro token. In più il gradiente della softmax in quella zona è quasi **zero**, e la rete smette di imparare. Lo scaling mantiene la softmax nella zona "morbida", dove i gradienti sono utili, soprattutto all'inizio dell'addestramento.
>
> Si può verificare facilmente:
> ```python
> q = torch.randn(B, T, 64); k = torch.randn(B, T, 64)
> (q @ k.transpose(-2, -1)).var()                # ≈ 64
> (q @ k.transpose(-2, -1) * 64**-0.5).var()     # ≈ 1
> ```

> ### 🔍 Approfondimento — Altri dettagli
>
> - **`register_buffer`:** `tril` non è un parametro da addestrare, ma deve seguire il modello quando lo si sposta su GPU (`.to(device)`) e venire salvato con lui. Un buffer fa esattamente questo.
> - **`tril[:T, :T]`:** in generazione la sequenza può essere più corta di `block_size`, quindi si usa solo la parte della maschera che serve.
> - **Dropout sui pesi:** azzera a caso alcuni collegamenti di attention, così il modello non dipende troppo da un singolo token (regolarizzazione).
> - **Costo:** la matrice `(T, T)` fa crescere memoria e calcolo come **T²**. Con T = 256 sono 65.536 punteggi per testa e per esempio. È il motivo per cui la finestra di contesto è limitata.
> - **Attention come grafo:** ogni token è un nodo che riceve "messaggi" (value) dai nodi precedenti, pesati dall'affinità. L'attention non sa nulla della **posizione** dei token, e per questo servono i position embedding (§9).
> - **Encoder vs decoder:** senza la maschera triangolare tutti i token vedono tutti gli altri (blocco *encoder*, come in BERT). Con la maschera si ottiene un blocco *decoder*, adatto alla generazione.
> - **Self vs cross-attention:** qui Q, K e V vengono tutti dalla stessa `x` (*self*-attention). Nella *cross*-attention (per esempio nella traduzione) le key e i value vengono da un'altra sequenza.

---

## 6. Multi-head attention

- Più teste lavorano **in parallelo**, ognuna con le proprie `W_Q`, `W_K`, `W_V`.
- Iperparametri: `n_head = 6`, `head_size = n_embd // n_head = 64`.
- Le uscite delle teste vengono **concatenate** (6 × 64 = 384) e poi **proiettate** di nuovo a `n_embd`.

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)    # (B, T, 384)
        return self.dropout(self.proj(out))
```

> ### 🔍 Approfondimento — Perché più teste invece di una grande?
>
> Una sola testa produce **una sola distribuzione di pesi** per ogni token: può "guardare" in un solo modo. Ma un token ha bisogno di più informazioni insieme. Per esempio:
> - testa 1 → il carattere immediatamente precedente;
> - testa 2 → l'inizio della parola corrente;
> - testa 3 → se siamo dentro una battuta di dialogo o nel nome di un personaggio;
> - …
>
> Con 6 teste ogni token può fare **6 "domande" diverse** contemporaneamente.
>
> **Il costo è lo stesso.** Confrontiamo i parametri di Q, K, V:
> - 1 testa da 384: 3 × (384 × 384) = 442.368
> - 6 teste da 64: 6 × 3 × (384 × 64) = 442.368
>
> Stessi parametri e stesso calcolo, ma più "punti di vista". Per questo si sceglie `head_size = n_embd / n_head`.

> ### 🔍 Approfondimento — A cosa serve la proiezione `proj`?
>
> Dopo la concatenazione, i primi 64 canali vengono dalla testa 1, i successivi dalla testa 2, e così via: le informazioni delle teste sono "affiancate" ma non mescolate. La proiezione lineare `384 → 384`:
> 1. **combina** le informazioni delle diverse teste;
> 2. riporta il risultato nello stesso "spazio" della connessione residua (§8), così si può sommare a `x` in modo sensato.

---

## 7. Rete feed-forward

- **Attention = comunicazione** tra i token.
- **FFN = calcolo** all'interno di ogni token: dopo aver raccolto le informazioni, ogni token le elabora da solo.
- Struttura: Linear che **espande 4×** → ReLU → Linear che **comprime** → Dropout.

```python
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),     # 384 → 1536
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),     # 1536 → 384
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
```

> ### 🔍 Approfondimento — Perché serve la FFN se c'è già l'attention?
>
> Guardiamo cosa calcola l'attention: `wei @ v` è una **media pesata** dei value, e i value sono funzioni **lineari** di `x`. A parte la softmax, l'attention si limita a **mescolare** informazioni già esistenti, senza trasformarle in modo complesso.
>
> La FFN aggiunge la **non-linearità** (ReLU). Senza di essa, due strati lineari uno dopo l'altro equivalgono a **un solo strato lineare**:
>
> $$W_2(W_1 x) = (W_2 W_1)x$$
>
> e la rete non potrebbe imparare funzioni complesse.
>
> **Perché viene applicata a ogni token separatamente?** La FFN agisce sull'ultima dimensione `C` e tratta ogni posizione `(b, t)` come un esempio indipendente. La comunicazione è già avvenuta nell'attention, e ora ogni token "ragiona" su quello che ha raccolto.

> ### 🔍 Approfondimento — Perché espandere 4×?
>
> - Lo strato nascosto più largo (1536) dà alla rete **più "neuroni"** con cui rappresentare combinazioni di caratteristiche. Dopo la ReLU ne restano attivi solo alcuni, e questo crea una rappresentazione ricca e "sparsa".
> - Il fattore 4 viene dal paper originale (*Attention Is All You Need*: 512 → 2048) ed è un buon compromesso empirico tra capacità e costo.
> - **Peso nel modello:** la FFN ha circa **il doppio dei parametri** dell'attention dello stesso blocco (1,18M contro 0,59M, vedi §11). È dove sta la maggior parte della "memoria" del modello.
>
> **ReLU:** `ReLU(z) = max(0, z)`. È semplice e veloce, e il suo gradiente vale 1 dove è attiva, quindi non si "spegne" come quello della sigmoide. GPT-2 usa una variante più morbida, la **GELU**.

---

## 8. Blocco Transformer

Mette insieme attention e FFN con **connessioni residue** e **Pre-LayerNorm**.

```python
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # comunicazione
        x = x + self.ffwd(self.ln2(x))   # calcolo
        return x
```

> ### 🔍 Approfondimento — Connessioni residue: il calcolo del gradiente
>
> Un blocco calcola `y = x + f(x)`. La derivata rispetto all'ingresso è:
>
> $$\frac{\partial y}{\partial x} = 1 + \frac{\partial f}{\partial x}$$
>
> Quel **"+1"** è fondamentale. In una rete profonda il gradiente che torna verso i primi strati è il **prodotto** delle derivate di tutti gli strati:
>
> - **Senza residui:** `f'₁ · f'₂ · … · f'ₙ`. Se ogni fattore vale 0.5, dopo 12 strati restano 0.5¹² ≈ **0.0002**: il gradiente *svanisce* e i primi strati non imparano.
> - **Con i residui:** ogni fattore è `(1 + f'ᵢ)`. Sviluppando il prodotto c'è sempre un termine **1** che arriva intatto: è una **"autostrada" per il gradiente**.
>
> **Il residual stream.** Si può immaginare `x` come un "nastro" che attraversa tutta la rete. Ogni blocco **legge** dal nastro (tramite LayerNorm), calcola qualcosa e **aggiunge** il suo contributo. Nessun blocco sostituisce l'informazione: la arricchisce.
>
> **All'inizio dell'addestramento** i blocchi contribuiscono poco, la rete si comporta quasi come una "identità" e quindi è facile da ottimizzare. Gradualmente i blocchi "si accendono".
>
> ⚠️ Il secondo residuo somma l'uscita della FFN a `x₁ = x + Attn(LN1(x))`, **non** all'`x` originale.

> ### 🔍 Approfondimento — LayerNorm: il calcolo
>
> Per **ogni token** separatamente, sui suoi `C = 384` valori:
>
> $$\mu = \frac{1}{C}\sum_{i=1}^{C} x_i \qquad \sigma^2 = \frac{1}{C}\sum_{i=1}^{C} (x_i - \mu)^2$$
>
> $$y_i = \gamma_i \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i$$
>
> - `x − μ`: **centra** i valori su 0.
> - `/ √(σ² + ε)`: li porta a **varianza 1**. `ε` (circa 1e-5) evita la divisione per zero.
> - `γ`, `β`: parametri **appresi** (384 + 384) che permettono alla rete di ri-scalare e spostare i valori, se le conviene.
>
> **Perché serve?** Passando da uno strato all'altro, i valori possono crescere o rimpicciolire in modo incontrollato. La normalizzazione mantiene gli ingressi di ogni sotto-strato in una scala stabile: gradienti più regolari, si possono usare learning rate più alti e l'addestramento è più veloce.
>
> **Perché LayerNorm e non BatchNorm?**
>
> | | BatchNorm | LayerNorm |
> |---|---|---|
> | Normalizza lungo | il batch (stessa caratteristica, esempi diversi) | le caratteristiche (stesso token) |
> | Dipende dagli altri esempi del batch? | sì | **no** |
> | Comportamento train vs inferenza | diverso (servono statistiche medie) | **identico** |
>
> LayerNorm tratta ogni token da solo, quindi funziona con qualsiasi batch size (anche 1, in generazione) e con sequenze di lunghezza variabile.

> ### 🔍 Approfondimento — Pre-LN vs Post-LN
>
> ```
> Post-LN (paper originale):   x = LN(x + f(x))
> Pre-LN  (GPT-2, nanoGPT):    x = x + f(LN(x))
> ```
>
> Con il **Post-LN** la normalizzazione sta *sul* residual stream: il gradiente deve attraversare una LayerNorm a ogni blocco e l'"autostrada" del +1 si interrompe. Le reti profonde diventano instabili e richiedono un *warm-up* accurato del learning rate.
>
> Con il **Pre-LN** il residual stream resta **pulito**: la normalizzazione vale solo per l'ingresso del sotto-strato. Il gradiente scorre liberamente e l'addestramento è più stabile. Il prezzo è che il residual stream non viene mai normalizzato, e per questo serve una **LayerNorm finale** (`ln_f`) prima dell'LM head.

> ### 🔍 Approfondimento — Dropout
>
> Durante l'addestramento, ogni valore viene azzerato con probabilità `p = 0.2`, e quelli rimasti vengono moltiplicati per `1/(1−p) = 1.25`. In questo modo il **valore atteso resta invariato** e, in inferenza (`model.eval()`), il dropout si può semplicemente spegnere senza ricalibrare nulla.
>
> **Perché serve qui?** 10,8M parametri su circa 1M di caratteri: il modello potrebbe **memorizzare** il testo. Il dropout costringe la rete a non dipendere da singoli neuroni, come addestrare tante sotto-reti diverse e farne la media.
>
> Nel modello il dropout compare in tre punti: sui pesi di attention, dopo la proiezione multi-head e alla fine della FFN.

---

## 9. Il modello GPT completo

1. **Token embedding** (`V → C`)
2. **+ Position embedding** (`block_size → C`), **appresi** e non sinusoidali come nel paper originale
3. **6 blocchi Transformer** in sequenza
4. **LayerNorm finale**
5. **LM head** lineare (`C → V`) che produce i logit

```python
class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks  = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                    # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = tok_emb + pos_emb                                                        # (B, T, C)
        x = self.blocks(x)                                                           # (B, T, C)
        x = self.ln_f(x)                                                             # (B, T, C)
        logits = self.lm_head(x)                                                     # (B, T, V)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]              # taglia alla finestra di contesto
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)  # solo l'ultima posizione
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
```

> ### 🔍 Approfondimento — Perché servono i position embedding?
>
> L'attention è **invariante rispetto all'ordine**: è una somma pesata, e se si mescolano i token il risultato per ognuno non cambia. Senza informazione sulla posizione, "cane morde uomo" e "uomo morde cane" sarebbero indistinguibili.
>
> La soluzione è **sommare** a ogni token un vettore che dipende dalla sua posizione:
>
> $$x_t = \text{TokEmb}(\text{carattere}_t) + \text{PosEmb}(t)$$
>
> **Perché sommare e non concatenare?** Sommare mantiene la dimensione a 384. In uno spazio ad alta dimensione la rete riesce comunque a "separare" le due informazioni, usando direzioni diverse per il contenuto e per la posizione.
>
> **Appresi vs sinusoidali:** il paper originale usa funzioni seno/coseno fisse. Qui la posizione è una semplice tabella `nn.Embedding(256, 384)` imparata come gli altri pesi. È più semplice e funziona bene, ma il modello **non può gestire posizioni oltre `block_size`**: non esiste un vettore per la posizione 256.

> ### 🔍 Approfondimento — Dettagli della generazione
>
> - **`idx[:, -block_size:]`:** la tabella delle posizioni ha solo 256 righe, quindi si passano al modello solo gli ultimi 256 caratteri. Il testo generato può essere lungo quanto si vuole, ma il modello "ricorda" solo gli ultimi 256 caratteri.
> - **`logits[:, -1, :]`:** il modello calcola previsioni per **tutte** le posizioni, ma in generazione interessa solo quella dopo l'ultimo carattere.
> - **Inefficienza:** a ogni nuovo carattere si ricalcola tutto da capo. I modelli in produzione usano una **KV-cache**, cioè salvano key e value già calcolati, per evitarlo.
>
> **Le forme lungo tutta la rete:**
> ```
> idx         (B, T)          interi
> tok_emb     (B, T, 384)
> pos_emb        (T, 384)     broadcasting sul batch
> x           (B, T, 384)
> blocks ×6   (B, T, 384)     la forma non cambia mai
> ln_f        (B, T, 384)
> logits      (B, T, 65)
> ```

---

## 10. Addestramento

```python
model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for it in range(max_iters):
    if it % eval_interval == 0:
        losses = estimate_loss()        # media su più batch, con model.eval() e torch.no_grad()
        print(f"step {it}: train {losses['train']:.4f}, val {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

> ### 🔍 Approfondimento — Il ciclo di addestramento
>
> 1. **Forward:** si calcolano i logit e la loss.
> 2. **`zero_grad`:** PyTorch *accumula* i gradienti, quindi vanno azzerati prima di ogni passo.
> 3. **`backward`:** la backpropagation calcola ∂loss/∂parametro per ogni peso.
> 4. **`step`:** l'ottimizzatore aggiorna i pesi nella direzione che riduce la loss.
>
> **Perché AdamW?**
> - **Adam** tiene una media mobile dei gradienti (*momentum*) e della loro grandezza al quadrato. Ogni parametro ha così un passo **adattivo**: grande dove i gradienti sono piccoli e stabili, piccolo dove sono grandi o rumorosi.
> - La **W** sta per *weight decay* "disaccoppiato": spinge leggermente i pesi verso zero come regolarizzazione, separatamente dall'aggiornamento adattivo.
> - **lr = 3e-4:** un valore classico e sicuro per Adam. Con un modello più grande Karpathy lo abbassa rispetto al bigram (1e-3), perché le reti profonde sono più sensibili.
>
> **Perché `estimate_loss` fa la media su molti batch?** La loss di un singolo batch è rumorosa. La media su, per esempio, 200 batch dà una stima affidabile. `torch.no_grad()` evita di salvare i dati per la backpropagation (risparmia memoria) e `model.eval()` spegne il dropout.
>
> **Ordini di grandezza** (dalla lezione, indicativi):
>
> | Modello | Loss di validazione | Perplessità ≈ e^loss |
> |---|---|---|
> | Casuale | ~4.17 | 65 |
> | Bigram | ~2.5 | ~12 |
> | GPT completo | ~1.5 | ~4.5 |
>
> Il GPT finale "esita" in media tra circa 4–5 caratteri invece che tra 65. Il testo generato ha l'aspetto di Shakespeare (nomi di personaggi, versi, punteggiatura), anche se il significato è spesso privo di senso.

---

## 11. Iperparametri e conteggio dei parametri

| Parametro | Valore | Ruolo |
|---|---|---|
| `n_embd` | 384 | dimensione dei vettori di ogni token |
| `n_head` | 6 | teste di attention per blocco |
| `n_layer` | 6 | numero di blocchi Transformer |
| `block_size` | 256 | lunghezza massima del contesto |
| `batch_size` | 64 | sequenze per passo |
| `dropout` | 0.2 | probabilità di azzeramento |
| `learning_rate` | 3e-4 (AdamW) | passo dell'ottimizzatore |
| **Parametri totali** | **≈ 10,79M** | |

> ### 🔍 Approfondimento — Da dove vengono i ~10,8M parametri?
>
> Un `nn.Linear(a, b)` ha `a·b` pesi più `b` bias (se presenti). Un `nn.Embedding(n, d)` ha `n·d` pesi. Una `LayerNorm(d)` ha `2d` parametri (γ e β).
>
> **Un blocco Transformer:**
>
> | Componente | Calcolo | Parametri |
> |---|---|---|
> | Q, K, V (6 teste, senza bias) | 3 × 384 × 384 | 442.368 |
> | Proiezione `proj` | 384 × 384 + 384 | 147.840 |
> | **Totale attention** | | **590.208** |
> | FFN strato 1 | 384 × 1536 + 1536 | 591.360 |
> | FFN strato 2 | 1536 × 384 + 384 | 590.208 |
> | **Totale FFN** | | **1.181.568** |
> | 2 × LayerNorm | 2 × (2 × 384) | 1.536 |
> | **Totale blocco** | | **1.773.312** |
>
> **Modello completo:**
>
> | Componente | Calcolo | Parametri |
> |---|---|---|
> | Token embedding | 65 × 384 | 24.960 |
> | Position embedding | 256 × 384 | 98.304 |
> | 6 blocchi | 6 × 1.773.312 | 10.639.872 |
> | LayerNorm finale | 2 × 384 | 768 |
> | LM head | 384 × 65 + 65 | 25.025 |
> | **Totale** | | **10.788.929 ≈ 10,79M** |
>
> **Cosa ci dice questo conteggio:**
> - Il **98,6%** dei parametri sta nei blocchi.
> - In ogni blocco la **FFN pesa il doppio** dell'attention.
> - Gli embedding sono minuscoli perché il vocabolario è di soli 65 caratteri. Con BPE (50.257 token) la sola tabella dei token embedding avrebbe 50.257 × 384 ≈ **19,3M** parametri, più dell'intero modello attuale.
>
> Verifica nel codice:
> ```python
> print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parametri')
> ```

---

## 12. Punti chiave

1. **Maschera causale** (`tril` → `masked_fill(-inf)` → `softmax`): ogni token presta attenzione solo ai token passati. Il `-inf` dà peso esattamente zero dopo la softmax, mantenendo la somma dei pesi a 1.
2. **Scaling per √d_k:** il prodotto scalare di vettori a varianza 1 ha varianza d_k. Dividere per √d_k la riporta a 1 ed evita che la softmax saturi e che i gradienti si annullino.
3. **Position embedding:** l'attention non conosce l'ordine, quindi la posizione va aggiunta esplicitamente sommando un vettore appreso a ogni token.
4. **Connessioni residue:** la derivata di `x + f(x)` contiene sempre un "+1", che crea un'autostrada per il gradiente e rende addestrabili le reti profonde.
5. **Pre-LayerNorm:** normalizzare l'ingresso dei sotto-strati, e non il residual stream, rende l'addestramento più stabile del Post-LN originale.
6. **L'attention è comunicazione, la FFN è calcolo:** un blocco Transformer alterna lo scambio di informazioni tra token e l'elaborazione non lineare dentro ogni token.
7. **Multi-head allo stesso costo:** 6 teste da 64 hanno gli stessi parametri di una testa da 384, ma permettono 6 "punti di vista" diversi.
8. **Controlli di sanità:** la loss iniziale deve essere circa ln(V) = 4.17. La varianza dei punteggi di attention dopo lo scaling deve essere circa 1. Il conteggio dei parametri deve tornare con i calcoli fatti a mano.

---

## Risorse correlate

- **Basi di PyTorch** usate nella lezione: `nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, `torch.tril`, `masked_fill`, `F.softmax`, `F.cross_entropy`, `torch.multinomial`, `register_buffer`.
- **Paper originale:** Vaswani et al., *Attention Is All You Need* (2017).
- **Struttura del blocco nel dettaglio:** `transformer_block_explained.md`.