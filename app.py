"""Run with: streamlit run app.py"""

import streamlit as st
import streamlit.components.v2 as components
from token_analysis import analyze_token_predictions

def toData(text, model_id):
    res = analyze_token_predictions(text, model_id)

    return dict(
        input_text=text,
        model_id=model_id,
        texts=res["readable_tokens"],
        probabilities=res["probabilities"],
        surprisal=res["surprisal"],
        entropy=res["shannon entropy"],
        excess_surprisal=res["excess surprisal"],
        ranks=res["ranks"],
        top10_probabilities=res["top 10 probabilities"],
        top10_text=res["top 10 text"],
    )





st.set_page_config(page_title="Text analyser", layout="wide")

st.html("""
    <style>
        @font-face {
            font-family: "Crimson";
            src: url("https://casagrande.de/fonts/crimson-roman-webfont.woff2") format("woff2");
            font-weight: 400;
            font-style: normal;
            font-display: swap;
        }

        :root {
            --bg-color: light-dark(rgb(246, 244, 239), rgb(24, 26, 27));
            --default-text: light-dark(rgb(45, 43, 39), rgb(230, 227, 220));
            --faded-text: light-dark(rgb(115, 112, 104), rgb(170, 167, 159));
            --navbar-rule: light-dark(rgb(210, 207, 199), rgb(56, 59, 61));
            --card-border: light-dark(rgb(207, 203, 194), rgb(69, 72, 74));
            --fig-bg: light-dark(rgb(218, 214, 205), rgb(39, 41, 42));
            --link-color: light-dark(rgb(55, 105, 165), rgb(126, 177, 229));
            --link-hover: light-dark(rgb(42, 82, 128), rgb(158, 193, 219));
            --card-header: light-dark(rgb(230, 230, 230), rgb(39, 41, 42));
            --highlight: light-dark(hsl(210 70% 75%), hsl(210 70% 35%));
        }
        
        body, main, header {
            background: var(--bg-color) !important;
            color: var(--default-text);
        }

        main > div:has(.st-key-page) { padding-inline: 0; }
        .st-key-page {
            width: 90%; max-width: 900px; margin: 0 auto 4em;
        }
        
        main h1 {
            font-family: "Crimson", Georgia, serif !important;
            font-size: clamp(2.3rem, 6vw, 3rem) !important;
            font-weight: 400 !important;
            text-align: center;
            color: var(--default-text);
            padding-bottom: 24px;
            margin-bottom: 20px;
        }
    </style>
""")



def analyse():
    request = st.session_state["editor"]["analyse"]
    st.session_state.result = toData(request["text"], request["model_id"])


page = st.container(key="page")
page.title("Text analyser")

editor = components.component(
    "text_analyser",

    html="""
        <div class="analyser">

            <div class="selectors">
                <select id="metric" aria-label="Metric">
                    <option value="probabilities">Probability</option>
                    <option value="surprisal">Surprisal</option>
                    <option value="entropy">Shannon entropy</option>
                    <option value="excess_surprisal">Excess surprisal</option>
                    <option value="alternatives">Alternative token predictions</option>
                </select>
                <select id="model" aria-label="Model">
                    <option value="Qwen/Qwen3-0.6B-Base">Qwen3 0.6B Base</option>
                    <option value="openai-community/gpt2">GPT-2</option>
                    <option value="LiquidAI/LFM3-1.7B">LFM3-1.7B</option>
                </select>
            </div>

            <textarea id="text" rows="7" placeholder="Type or paste a passage here…"></textarea>
            
            <div class="controls">
                <button class="analyse" disabled>Analyse</button>

                <div class="legend">
                    <div class="legend-gradient"></div>
                    <div class="legend-labels">
                        <span>Lowest value</span>
                        <span>Highest value</span>
                    </div>
                </div>
            </div>
            
            <p id="hint"></p>
            <p id="summary" aria-live="polite" hidden></p>

        <div class="result"></div>

        </div>
        """,

    css="""
        .analyser {
            font: 1.2em "Crimson", Georgia, serif;
            color: var(--default-text);
        }

        label { 
            display: block; 
            margin-bottom: 10px; 
            font-size: 1.2em; 
        }

        .selectors {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 18px;
        }

        select {
            max-width: 100%;
            font: inherit;
            font-size: 0.9rem;
            color: var(--default-text);
            background: var(--fig-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            padding: 0.7rem 1rem;
            cursor: pointer;
        }

        select:focus-visible {
            outline: 2px solid var(--link-color);
            outline-offset: 2px;
        }

        textarea {
            box-sizing: border-box; 
            width: 100%; 
            margin-bottom: 18px; 
            padding: 16px 18px;
            font: inherit; 
            color: inherit; 
            resize: vertical;
            background: var(--fig-bg);
            border: 1px solid var(--card-border); 
            border-radius: 2px;
        }

        textarea::placeholder { 
        color: var(--faded-text); opacity: 1; 
        }

        textarea:focus-visible {
            outline: none;
        }

        .controls {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
        }

        .legend {
            width: 300px;
            max-width: 50%;
        }

        .legend-gradient {
            height: 12px;
            border-radius: 4px;
            background: linear-gradient(
                to right,
                light-dark(hsl(120 45% 84%), hsl(120 45% 26%)),
                light-dark(hsl(60 45% 84%), hsl(60 45% 26%)),
                light-dark(hsl(0 45% 84%), hsl(0 45% 26%))
            );
        }

        .legend.inverted .legend-gradient {
            transform: scaleX(-1);
        }

        .legend-labels {
            display: flex;
            justify-content: space-between;
            margin-top: 4px;
            font-size: 12px;
            opacity: 0.7;
        }

        .analyse {
            min-height: 44px; 
            padding: 7px 28px; 
            font: inherit;
            color: var(--default-text); 
            background: var(--navbar-rule);
            border: 1px solid var(--card-border); 
            border-radius: 10px; cursor: pointer;
        }

        .analyse:hover:enabled { 
        background: var(--card-header); 
        text-decoration: underline; 
        }
        
        .analyse:disabled { 
        color: var(--faded-text); 
        border-color: var(--card-border); 
        cursor: default; 
        }

        #hint { 
        margin: 14px 0 0; 
        color: var(--faded-text); 
        font-size: .85em; 
        }

        #summary {
            margin: 18px 0 0;
            font-size: .9em;
        }
        
        .result { 
        margin-top: 28px; 
        white-space: pre-wrap; 
        line-height: 1.8; 
        overflow-wrap: anywhere; 
        }

        .result:not(:empty) { 
        border-top: 1px solid var(--navbar-rule); 
        padding-top: 28px; 
        }

        .token {
            position: relative; 
            color: var(--default-text); 
            border-radius: 2px; 
            cursor: pointer;
            background: light-dark(hsl(var(--token-hue) 45% 84%), hsl(var(--token-hue) 45% 26%));
        }

        .token.selected {
            background: var(--highlight);
        }

        .token.selected::after {
            content: attr(data-value);
            position: absolute; 
            bottom: 100%; left: 0; 
            z-index: 1;
            padding: 5px 10px; 
            background: var(--default-text); 
            color: var(--bg-color);
            border-radius: 2px; 
            white-space: pre;
            font-size: 16px;
        }

        .token:last-child.selected::after {
        left: auto; 
        right: 0; 
        }


    """,
    
    js=r"""
        import renderMathInElement from "https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/contrib/auto-render.mjs";


        const metrics = {
            probabilities: {
                inverted: true,
                hint: String.raw`Measures how likely(\(p_t\)) the model considers the actual token given the preceding context. Expressed as a percentage.`
            },
            surprisal: {
                inverted: false,
                summaryLabel: 'surprisal',
                hint: String.raw`Measures how unexpected the actual token is according to the model. Calculated as \(S=-\log_2(p_t)\) and measured in bits.`
            },
            alternatives: {
                inverted: false,
                hint: "Shows the ten most likely token predictions and their probabilities. Tokens are coloured according to the log of their actual prediction rank."
            },
            entropy: {
                inverted: false,
                summaryLabel: 'Shannon entropy',
                hint: String.raw`Measures the model's uncertainty about the next token given the preceding context. Calculated as \(H_t=-\sum_{i=1}^{|V|}p_{t,i}\log_2(p_{t,i})\) across the entire vocabulary and measured in bits.`
            },
            excess_surprisal: {
                inverted: false,
                summaryLabel: 'Excess surprisal',
                hint: String.raw`Measures how much more or less surprising the observed token is than expected under the model's predicted distribution. Calculated as \(\Delta I_t=-\log_2(p_t)-H_t\) and measured in bits. Positive values indicate greater-than-expected surprisal, negative values indicate lower-than-expected surprisal, and zero indicates that surprisal equals Shannon entropy.`
            },
        };

        export default function ({ parentElement, data, setTriggerValue }) {
            const input = parentElement.querySelector('textarea');
            const button = parentElement.querySelector('.analyse');
            const result = parentElement.querySelector('.result');
            const metric = parentElement.querySelector('#metric');
            const model = parentElement.querySelector('#model');
            const legend = parentElement.querySelector('.legend');
            const hint = parentElement.querySelector('#hint');
            const summary = parentElement.querySelector('#summary');

            button.disabled = !input.value.trim();

            let valid = !!data && data.model_id === model.value
                && data.input_text === input.value;

            function clearResults() {
                result.innerHTML = '';
                summary.textContent = '';
                summary.hidden = true;
            }

            if (!valid) clearResults();

            const invalidate = () => {
                valid = false;
                clearResults();
                button.disabled = !input.value.trim();
            };

            input.oninput = invalidate;
            model.onchange = invalidate;

            button.onclick = () => {
                valid = false;
                clearResults();
                setTriggerValue('analyse', {
                    text: input.value,
                    model_id: model.value,
                });
            };

            function render() {
                const { inverted, hint: description, summaryLabel } = metrics[metric.value];

                summary.textContent = '';
                summary.hidden = true;

                legend.classList.toggle('inverted', inverted);
                hint.textContent = description;

                renderMathInElement(hint, {
                    delimiters: [
                        { left: "\\(", right: "\\)", display: false }
                    ],
                    output: "mathml",
                    throwOnError: false
                });

                if (!valid) return;

                const { texts } = data;
                const alternatives = metric.value === 'alternatives';

                const values = alternatives
                    ? data.ranks
                    : data[metric.value];

                if (summaryLabel && values.length > 0) {
                    const total = values.reduce((sum, value) => sum + value, 0);
                    const average = total / values.length;
                    summary.textContent = `Average ${summaryLabel}: ${average.toFixed(2)} bits/token` +
                        ` · Total ${summaryLabel}: ${total.toFixed(2)} bits`;
                    summary.hidden = false;
                }

                const low = Math.min(...values);
                const high = Math.max(...values);

                result.innerHTML = '';

                texts.forEach((text, i) => {
                    const token = document.createElement('span');
                    const value = values[i];

                const ratio = high === low
                    ? 0.5
                    : alternatives
                        ? (Math.log(value) - Math.log(low)) /
                        (Math.log(high) - Math.log(low))
                        : (value - low) / (high - low);

                    token.className = 'token';
                    token.textContent = text;
                    
                    if (alternatives) {
                        token.dataset.value = `Actual rank: ${value}\n\n` +
                            data.top10_text[i]
                                .map((prediction, j) => {
                                    const probability = data.top10_probabilities[i][j];

                                    return `${j + 1}. ${JSON.stringify(prediction)}: ${(probability * 100).toFixed(2)}%`;
                                })
                                .join('\n');
                    } else {
                        token.dataset.value = `value: ${value}`;
                    }
                    
                    const hue = 120 * (inverted ? ratio : 1 - ratio);

                    token.style.setProperty('--token-hue', hue);

                    token.onclick = () => {
                        const selected = result.querySelector('.selected');
                        if (selected) selected.classList.remove('selected');
                        if (selected !== token) token.classList.add('selected');
                    };

                    result.appendChild(token);
                });
            }

            metric.onchange = render;

            render();
        }

    """,
)

with page:
    editor(
        key="editor",
        data=st.session_state.get("result"),
        on_analyse_change=analyse,
    )
