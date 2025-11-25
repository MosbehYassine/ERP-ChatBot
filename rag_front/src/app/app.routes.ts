import { Routes } from '@angular/router';
import { LoginComponent } from './auth/login/login';
import { SignupComponent } from './auth/signup/signup';
import { ChatBoxComponent } from './chat/chat-box/chat-box';
import { authGuard } from './guards/auth-guard';

export const routes: Routes = [
  { path: '', redirectTo: 'login', pathMatch: 'full' },
  { path: 'login', component: LoginComponent },
  { path: 'signup', component: SignupComponent },
  { path: 'chat/:id', component: ChatBoxComponent, canActivate: [authGuard] },
  { path: 'chat', component: ChatBoxComponent, canActivate: [authGuard] }, // <-- ID de conversation
  { path: '**', redirectTo: '/login' }
];
