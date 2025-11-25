import { Component } from '@angular/core';
import { FormBuilder, FormGroup, Validators, ReactiveFormsModule } from '@angular/forms';
import { AuthService } from '../../services/auth';
import { ChatService } from '../../services/chat';
import { Router } from '@angular/router';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';

@Component({
  selector: 'app-login',
  templateUrl: './login.html',
  styleUrls: ['./login.css'],
  standalone: true,
  imports: [
    CommonModule,           // ✅ pour *ngIf, *ngFor, etc.
    ReactiveFormsModule ,
    RouterLink     // ✅ pour formGroup
  ]
})
export class LoginComponent {
  loginForm: FormGroup;
  errorMessage: string = '';

  constructor(
    private fb: FormBuilder,
    private authService: AuthService,
    private ChatService: ChatService,
    private router: Router
  ) {
    // ✅ Formulaire avec username et password
    this.loginForm = this.fb.group({
      username: ['', Validators.required],
      password: ['', Validators.required],
    });
  }

  onSubmit(): void {
    if (this.loginForm.invalid) {
      this.errorMessage = 'Veuillez remplir tous les champs.';
      return;
    }

    const { username, password } = this.loginForm.value;

    this.authService.login(username, password).subscribe({
      next: (res) => {
        console.log('✅ Connexion réussie :', res);

        // stockage des tokens
        localStorage.setItem('access', res.access);
        localStorage.setItem('refresh', res.refresh);

        this.ChatService.createConversation('Nouvelle conversation').subscribe({
      next: (convRes: any) => {
        console.log('✅ Conversation créée', convRes);

        // Rediriger directement vers cette conversation
        this.router.navigate(['/chat', convRes.id]);
      },
      error: (err) => {
        console.error('❌ Erreur création conversation', err);
        this.router.navigate(['/chat']);
      }
    });
  },
      error: (err) => {
        console.error('❌ Erreur connexion :', err);
        this.errorMessage = err.error?.detail || 'Identifiants incorrects.';
      }
    });
  }
}
