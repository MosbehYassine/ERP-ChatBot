import { Component } from '@angular/core';
import { FormBuilder, FormGroup, Validators, ReactiveFormsModule } from '@angular/forms';
import { Router } from '@angular/router';
import { AuthService } from '../../services/auth';
import { ChatService } from '../../services/chat';
import { CommonModule } from '@angular/common';

@Component({
  selector: 'app-signup',
  standalone: true,
  imports: [CommonModule, ReactiveFormsModule],
  templateUrl: './signup.html',
  styleUrls: ['./signup.css']
})
export class SignupComponent {
  signupForm: FormGroup;
  errorMessage: string = '';

  constructor(
    private fb: FormBuilder,
    private authService: AuthService,
    private ChatService: ChatService,
    private router: Router
  ) {
    this.signupForm = this.fb.group({
      username: ['', Validators.required],
      email: ['', [Validators.required, Validators.email]],
      password: ['', [Validators.required, Validators.minLength(6)]]
    });
  }

  signup() {
    if (this.signupForm.invalid) {
      this.errorMessage = 'Veuillez corriger les erreurs dans le formulaire.';
      return;
    }

    const { username, email, password } = this.signupForm.value;

    // Étape 1 : Création de l'utilisateur
    this.authService.signup({ username, email, password }).subscribe({
      next: (res) => {
        console.log('✅ Utilisateur créé avec succès', res);

        // Étape 2 : Connexion automatique avec username + password
        this.authService.login(username, password).subscribe({
          next: (loginRes: any) => {
            console.log('✅ Connexion réussie après inscription', loginRes);

            // Stockage des tokens
            localStorage.setItem('access_token', loginRes.access);
            localStorage.setItem('refresh_token', loginRes.refresh);

            // Redirection directe vers le chat
            this.ChatService.createConversation('Nouvelle conversation').subscribe({
      next: (convRes: any) => {
        console.log('✅ Conversation créée après inscription', convRes);
        this.router.navigate(['/chat', convRes.id]);
      },
      error: (err) => {
        console.error('❌ Erreur création conversation', err);
        this.router.navigate(['/chat']);
      }
    });
  },
          error: (loginErr) => {
            console.error('❌ Erreur lors de la connexion auto', loginErr);
            this.errorMessage = 'Compte créé mais problème de connexion. Veuillez vous connecter.';
            this.router.navigate(['/login']);
          }
        });
      },
      error: (err) => {
        console.error('❌ Erreur d\'inscription :', err);
        if (err.error) {
          this.errorMessage = Object.values(err.error).flat().join(' ');
        } else {
          this.errorMessage = 'Une erreur est survenue. Veuillez réessayer.';
        }
      }
    });
  }
}
