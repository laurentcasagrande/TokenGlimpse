"""Run with: streamlit run visualiseSurprisal.py"""

import streamlit as st
import streamlit.components.v2 as components
from time import sleep


def toData(text):
    texts  = ['The', ' cat', ' sat', ' on', ' the', ' underworld', '.']
    values = [0.0, 13.320518493652344, 6.077388763427734, 0.5519503951072693, 0.5938399434089661, 22.798351287841797, 3.722985029220581]

    return texts, values


def analyse():
    request = st.session_state["editor"]["analyse"]
    texts, values = toData(request["text"])
    st.session_state.result = dict(id=request["id"], texts=texts, values=values)


st.title("Text analyser")

editor = components.component(
    "text_analyser",

    html="""<textarea id="text" rows="7"></textarea>
        <button class="analyse" disabled>Analyse</button>
        <div class="result"></div>
        """,

    css="""
        textarea {
            width: 90%; margin: 0 0 calc(1em + 10px); padding: 0px;
            font: inherit; color: inherit; resize: vertical;
            background: var(--st-secondary-background-color);
            border: 1px solid #888; border-radius: 6px;
        }
        .analyse { padding: 0px; cursor: pointer; }
        .result { margin-top: 24px; white-space: pre-wrap; line-height: 2; overflow-wrap: anywhere; }
        .token { position: relative; color: black; border-radius: 3px; cursor: pointer; }
        .token:focus::after {
            content: "value: " attr(data-value);
            position: absolute; bottom: 100%; left: 0; z-index: 1;
            padding: 0px; background: #222; color: white;
            border-radius: 4px; white-space: nowrap; font-size: 14px;
        }
    """,
    
    js="""
        export default function ({ parentElement, data, setTriggerValue }) {
            const input = parentElement.querySelector('textarea');
            const button = parentElement.querySelector('.analyse');
            const result = parentElement.querySelector('.result');

            input.oninput = () => {
                result.replaceChildren();
                input.dataset.pending = '';
                button.disabled = !input.value.trim();
            };

            button.onclick = () => {
                result.replaceChildren();
                input.dataset.pending = crypto.randomUUID();
                button.disabled = true;
                setTriggerValue('analyse', {
                    id: input.dataset.pending, text: input.value
                });
            };

            // Ignore results if the text was edited while Python was running.
            if (data && data.id === input.dataset.pending) {
                input.dataset.pending = '';
                button.disabled = false;
                const low = Math.min(...data.values);
                const high = Math.max(...data.values);
                data.texts.forEach((text, i) => {
                    const token = document.createElement('span');
                    const ratio = (data.values[i] - low) / (high - low || 1);
                    token.className = 'token';
                    token.tabIndex = 0;
                    token.setAttribute('role', 'button');
                    token.textContent = text;
                    token.dataset.value = data.values[i];
                    token.style.background = `hsl(${120 * (1 - ratio)} 75% 80%)`;
                    token.onclick = () => token.focus();
                    token.onkeydown = event => {
                        if (event.key === 'Escape') token.blur();
                    };
                    result.appendChild(token);
                });
            }
        }
    """,
)

editor(
    key="editor",
    data=st.session_state.get("result"),
    on_analyse_change=analyse,
)
