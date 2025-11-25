import { Injectable } from '@angular/core';
import { ApiService } from './api';
import { Observable } from 'rxjs';
import { switchMap } from 'rxjs/operators';


@Injectable({
  providedIn: 'root'
})
export class ChatService {
  constructor(private api: ApiService) {}

  // 📌 Poser une question
  sendMessage(message: string, conversationId?: number): Observable<any> {
    return this.api.post('/chat/ask/', { question: message, conversation_id: conversationId });
  }

  // 📌 Liste des conversations
  getConversations(): Observable<any> {
  return this.cleanupConversations().pipe(
    switchMap(() => this.api.get('/chat/conversations/'))
  );
}

  // 📌 Créer une nouvelle conversation
  createConversation(title: string): Observable<any> {
    return this.api.post('/chat/conversations/create/', { title });
  }

  // 📌 Récupérer les messages d’une conversation
  getMessages(conversationId: number): Observable<any> {
    return this.api.get(`/chat/conversations/${conversationId}/messages/`);
  }

  // 📌 Créer un message dans une conversation
  createMessage(conversationId: number, content: string, role: string = 'user'): Observable<any> {
    return this.api.post(`/chat/conversations/${conversationId}/messages/create/`, { content, role });
  }

  // 📌 Supprimer automatiquement les conversations vides
cleanupConversations(): Observable<any> {
  return this.api.delete('/chat/conversations/cleanup/');
}
}
