// chatbox.ts
import { Component, OnInit, OnDestroy, ElementRef, ViewChild } from '@angular/core'; // AJOUT: ElementRef, ViewChild
import { FormsModule } from '@angular/forms';
import { ChatService } from '../../services/chat';
import { ActivatedRoute } from '@angular/router';
import { CommonModule } from '@angular/common';
import { Subscription } from 'rxjs';

@Component({
  selector: 'app-chat-box',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './chat-box.html',
  styleUrls: ['./chat-box.css']
})
export class ChatBoxComponent implements OnInit, OnDestroy {
  conversationId!: number;
  message = '';
  messages: any[] = [];
  today: Date = new Date(); // AJOUT: Propriété today pour la date
  private routeSub!: Subscription;

  // AJOUT: Pour scroller automatiquement vers le bas
  @ViewChild('chatWindow', { static: false }) private chatWindow!: ElementRef;

  constructor(private chatService: ChatService, private route: ActivatedRoute) { }

  ngOnInit(): void {
    this.routeSub = this.route.paramMap.subscribe(params => {
      const newId = Number(params.get('id'));
      if (newId && newId !== this.conversationId) {
        this.conversationId = newId;
        this.loadMessages();
      }
    });
  }

  ngOnDestroy(): void {
    if (this.routeSub) {
      this.routeSub.unsubscribe();
    }
  }

  // AJOUT: Fonction pour scroller en bas
  scrollToBottom(): void {
    try {
      this.chatWindow.nativeElement.scrollTop = this.chatWindow.nativeElement.scrollHeight;
    } catch (err) {
      console.error('Could not scroll to bottom:', err);
    }
  }

  loadMessages() {
    if (!this.conversationId) return;

    this.chatService.getMessages(this.conversationId).subscribe({
      next: (res) => {
        // Map messages and restore feedback status if it exists
        this.messages = res.map((msg: any) => ({
          ...msg,
          // If feedback exists, mark as submitted and store the type
          feedbackSubmitted: msg.feedback ? true : false,
          feedbackType: msg.feedback?.feedback_type || null,
          // Load reasoning from API (now available via serializer)
          reasoning: msg.reasoning || "",
          showReasoning: false
        }));
        // AJOUT: Scroller après le chargement des messages initiaux
        setTimeout(() => this.scrollToBottom(), 100);
      },
      error: (err) => console.error(err)
    });
  }

  sendMessage() {
    if (!this.conversationId || !this.message.trim()) { // S'assurer que le message n'est pas vide
      return;
    }

    const question = this.message;
    this.message = ''; // Vider le champ immédiatement

    // 1. Ajouter le message utilisateur immédiatement
    this.messages.push({
      role: "user",
      content: question,
      timestamp: new Date()
    });

    // 2. AJOUT: Ajouter un message du bot "en attente" avec l'indicateur de saisie
    const botWaitingMessage = {
      role: "assistant",
      content: "", // Le contenu sera les points animés via CSS
      fullContent: "",
      retrieved_chunks: [],
      showDetails: false,
      typing: true, // IMPORTANT: active l'indicateur de saisie
      timestamp: new Date()
    };
    this.messages.push(botWaitingMessage);

    // AJOUT: Scroller après l'ajout des messages
    setTimeout(() => this.scrollToBottom(), 10);

    // 3. Appel API pour obtenir la réponse
    this.chatService.sendMessage(question, this.conversationId).subscribe({ // Utilisez 'question' ici
      next: (res) => {
        // Trouvez le message du bot en attente et mettez-le à jour
        const index = this.messages.indexOf(botWaitingMessage);
        if (index > -1) {
          const receivedContent = res.response || "";

          // Mettre à jour le message d'attente directement au lieu d'en créer un nouveau
          this.messages[index].id = res.message_id;  // Store ID for feedback
          this.messages[index].fullContent = receivedContent;
          this.messages[index].retrieved_chunks = res.retrieved_chunks || [];
          this.messages[index].reasoning = res.reasoning || "";  // Chain of Thought reasoning
          this.messages[index].showDetails = false;
          this.messages[index].showReasoning = false;  // Collapsed by default
          // IMPORTANT: Désactivez 'typing' après l'animation ou si pas d'animation de texte
          this.messages[index].typing = false;

          // Votre animation "typing" caractère par caractère existante
          let i = 0;
          const interval = setInterval(() => {
            if (i < this.messages[index].fullContent.length) {
              this.messages[index].content += this.messages[index].fullContent[i];
              i++;
              // AJOUT: Scroller pendant l'animation de saisie
              this.scrollToBottom();
            } else {
              clearInterval(interval);
              this.messages[index].typing = false; // Fin de l’écriture → bouton disponible
              // AJOUT: Scroller une dernière fois
              this.scrollToBottom();
            }
          }, 20); // vitesse d’écriture (20ms par caractère)

        } else {
          // Fallback au cas où le message d'attente n'est pas trouvé (peu probable)
          this.messages.push({
            role: "assistant",
            content: res.response || "",
            fullContent: res.response || "",
            retrieved_chunks: res.retrieved_chunks || [],
            showDetails: false,
            typing: false,
            timestamp: new Date()
          });
          setTimeout(() => this.scrollToBottom(), 10);
        }
      },
      error: (err) => {
        // En cas d'erreur, mettez à jour le message d'attente avec l'erreur
        const index = this.messages.indexOf(botWaitingMessage);
        if (index > -1) {
          this.messages[index].content = "Erreur : " + (err.error?.detail || err.message || "Une erreur est survenue.");
          this.messages[index].fullContent = this.messages[index].content;
          this.messages[index].typing = false;
          setTimeout(() => this.scrollToBottom(), 10);
        } else {
          this.messages.push({
            role: "assistant",
            content: "Erreur : " + (err.error?.detail || err.message || "Une erreur est survenue."),
            showDetails: false,
            retrieved_chunks: [],
            typing: false,
            timestamp: new Date()
          });
          setTimeout(() => this.scrollToBottom(), 10);
        }
      }
    });
  }

  toggleDetails(msg: any) {
    msg.showDetails = !msg.showDetails;
  }

  // Human-in-the-Loop: Submit feedback for a bot message
  submitFeedback(msg: any, type: 'positive' | 'negative') {
    // Prevent multiple feedback submissions
    if (!msg.id || msg.feedbackSubmitted) return;

    this.chatService.submitFeedback(msg.id, type).subscribe({
      next: () => {
        msg.feedbackSubmitted = true;
        msg.feedbackType = type;
      },
      error: (err) => {
        console.error('Feedback submission error:', err);
      }
    });
  }
}