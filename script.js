
const messagesEl = document.getElementById('messages');
const input = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');

let sessionId = localStorage.getItem('session_id');

if (!sessionId) {
    sessionId = crypto.randomUUID();
    localStorage.setItem('session_id', sessionId);
}

function addMessage(text, who = 'bot') {

    if (who === 'bot') {

        // Δημιουργία γραμμής chatbot
        const row = document.createElement('div');
        row.className = 'message-row bot';

        // Δημιουργία στρογγυλού logo
        const avatar = document.createElement('img');
        avatar.src = 'https://www.asianhouse.gr/wp-content/uploads/2026/11/ASIAN-HOUSE-LOGO-BLACK.jpg';
        avatar.className = 'bot-avatar';
        avatar.alt = 'Asian House';

        // Δημιουργία φυσαλίδας απάντησης
        const bubble = document.createElement('div');
        bubble.className = 'bubble bot';

        let formatted = text.replace(/\\n/g, "\n");
        bubble.innerHTML = marked.parse(formatted);

        // Links σε νέα καρτέλα
        const links = bubble.querySelectorAll('a');

        links.forEach(link => {
            link.setAttribute('target', '_blank');
            link.setAttribute('rel', 'noopener noreferrer');
        });

        // Προσθήκη avatar και απάντησης
        row.appendChild(avatar);
        row.appendChild(bubble);

        messagesEl.appendChild(row);

    } else {

        const bubble = document.createElement('div');
        bubble.className = 'bubble user';
        bubble.textContent = text;

        messagesEl.appendChild(bubble);
    }

    messagesEl.scrollTop = messagesEl.scrollHeight;
}


// Αρχικό μήνυμα
addMessage(`Γεια σου!!! Πώς μπορώ να σε βοηθήσω;

Μπορώ να σου δώσω πληροφορίες σχετικά με τα φαγητά και τις επίσημες αλλεργίες.

Θα ήθελες πληροφορίες για τα μαγαζιά;`);


async function send() {

    const val = input.value.trim();
    if (!val) return;

    addMessage(val, 'user');

    input.value = '';
    sendBtn.disabled = true;

    try {

        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                question: val,
                session_id: sessionId
            })
        });

        const data = await res.json();

        if (data.session_id) {
            sessionId = data.session_id;
            localStorage.setItem('session_id', sessionId);
        }

        addMessage(data.answer, 'bot');

    } catch (err) {

        addMessage('Σφάλμα server', 'bot');

    } finally {

        sendBtn.disabled = false;
    }
}

sendBtn.addEventListener('click', send);

input.addEventListener('keydown', e => {
    if (e.key === 'Enter') send();
});
