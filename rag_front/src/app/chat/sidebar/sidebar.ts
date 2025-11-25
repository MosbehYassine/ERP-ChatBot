import { Component, OnInit, Output, EventEmitter } from '@angular/core';
import { ChatService } from '../../services/chat';
import { Router, ActivatedRoute, NavigationEnd } from '@angular/router';
import { CommonModule } from '@angular/common';
import { filter } from 'rxjs/operators';
import { RouterModule } from '@angular/router';

@Component({
  selector: 'app-sidebar',
  standalone: true,
  imports: [CommonModule, RouterModule],
  templateUrl: './sidebar.html',
  styleUrls: ['./sidebar.css'],
})
export class SidebarComponent implements OnInit {
  isSidebarCollapsed: boolean = false;
  conversations: any[] = [];
  activeConversationId: number | null = null;

  @Output() toggleCollapseEvent = new EventEmitter<boolean>(); // ← Événement pour parent

  constructor(
    private chatService: ChatService,
    private router: Router,
    private activatedRoute: ActivatedRoute
  ) {
    this.router.events.pipe(
      filter(event => event instanceof NavigationEnd)
    ).subscribe(() => {
      this.updateActiveConversationId();
    });
  }

  ngOnInit(): void {
    this.loadConversations();
    this.updateActiveConversationId();
  }

  toggleCollapse(): void {
    this.isSidebarCollapsed = !this.isSidebarCollapsed;
    this.toggleCollapseEvent.emit(this.isSidebarCollapsed); // ← émission
  }

  closeSidebar(): void {
    this.isSidebarCollapsed = true;
    this.toggleCollapseEvent.emit(true); // ← émission
  }

  loadConversations() {
    this.chatService.getConversations().subscribe({
      next: (res) => {
        this.conversations = res;
      },
      error: (err) => {
        console.error('Erreur chargement conversations', err);
      },
    });
  }

  openConversation(conversationId: number) {
    this.router.navigate(['/chat', conversationId]);
    this.activeConversationId = conversationId;
  }

  createConversation() {
    this.chatService.createConversation('Nouvelle conversation').subscribe({
      next: (convRes: any) => {
        console.log('✅ Conversation créée après inscription', convRes);
        this.router.navigate(['/chat', convRes.id]);
        this.loadConversations();
      },
      error: (err) => {
        console.error('Erreur création conversation', err);
      },
    });
  }

  updateActiveConversationId(): void {
    const urlSegments = this.router.url.split('/');
    const chatIndex = urlSegments.indexOf('chat');
    if (chatIndex > -1 && chatIndex + 1 < urlSegments.length) {
      const id = parseInt(urlSegments[chatIndex + 1], 10);
      this.activeConversationId = !isNaN(id) ? id : null;
    } else {
      this.activeConversationId = null;
    }
  }
}
